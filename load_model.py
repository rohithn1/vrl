import time
import threading
import cv2
import mujoco
import numpy as np
from flask import Flask, Response, render_template_string, request
import asyncio
import websockets
from robot_descriptions import go2_mj_description
import os

# ---------------- Config ----------------
FPS = 60
DT = 1.0 / FPS
# Use full screen dimensions - will be updated dynamically
WIDTH, HEIGHT = 1920, 1080  # Default fallback

# ---------------- Globals ----------------
latest_frame = None
frame_lock = threading.Lock()
simulation_event = threading.Event()
data_lock = threading.Lock()

print("🔧 Loading model...", flush=True)
scene_path = os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml")
print(f"📄 Loading scene: {scene_path}", flush=True)
model = mujoco.MjModel.from_xml_path(scene_path)
# model.opt.gravity[:] = 0
data = mujoco.MjData(model)

cam = mujoco.MjvCamera()
opt = mujoco.MjvOption()
scene = mujoco.MjvScene(model, maxgeom=10000)
mujoco.mjv_defaultCamera(cam)
mujoco.mjv_defaultOption(opt)
mujoco.mj_forward(model, data)

# Camera defaults
cam.azimuth = 90
cam.elevation = -20
cam.distance = 3.0
cam.lookat[:] = [0, 0, 0.5]

# ---------------- Flask App ----------------
app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Go2 Stream</title>
  <style>
    body {
      margin: 0;
      padding: 0;
      background: #000;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
    }
    .container {
      position: relative;
      width: 100vw;
      height: 100vh;
    }
    img {
      width: 100vw;
      height: 100vh;
      object-fit: cover;
      display: block;
      pointer-events: none;
      user-select: none;
      -webkit-user-drag: none;
    }
    #overlay {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      z-index: 10;
      cursor: grab;
    }
    #overlay:active {
      cursor: grabbing;
    }
    #simulateBtn {
      position: absolute;
      top: 16px;
      left: 16px;
      z-index: 20;
      padding: 10px 14px;
      border: none;
      border-radius: 8px;
      background: rgba(255,255,255,0.9);
      color: #111;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    #simulateBtn[disabled] {
      opacity: 0.6;
      cursor: not-allowed;
    }
    #resetBtn {
      position: absolute;
      top: 16px;
      left: 110px;
      z-index: 20;
      padding: 10px 14px;
      border: none;
      border-radius: 8px;
      background: rgba(255,255,255,0.9);
      color: #111;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    #resetBtn[disabled] {
      opacity: 0.6;
      cursor: not-allowed;
    }
  </style>
</head>
<body>
  <div class="container">
    <img src="/video" alt="stream">
    <canvas id="overlay"></canvas>
    <button id="simulateBtn" disabled>Start</button>
    <button id="resetBtn" disabled>Reset</button>
  </div>
  <script>
    let ws = new WebSocket("ws://127.0.0.1:8765");
    let dragging = false;
    let lastX, lastY;
    let simRunning = false;

    const canvas = document.getElementById('overlay');
    const btn = document.getElementById('simulateBtn');
    const resetBtn = document.getElementById('resetBtn');

    function setButtonState() {
      btn.textContent = simRunning ? 'Stop' : 'Start';
    }

    ws.addEventListener('open', () => {
      btn.disabled = false;
      resetBtn.disabled = false;
    });

    ws.addEventListener('close', () => {
      btn.disabled = true;
      resetBtn.disabled = true;
    });

    btn.addEventListener('click', () => {
      if (ws.readyState !== WebSocket.OPEN) return;
      if (!simRunning) {
        ws.send('SIM_START');
        simRunning = true;
      } else {
        ws.send('SIM_STOP');
        simRunning = false;
      }
      setButtonState();
    });

    resetBtn.addEventListener('click', () => {
      if (ws.readyState !== WebSocket.OPEN) return;
      ws.send('SIM_RESET');
      simRunning = false;
      setButtonState();
    });

    const ctx = canvas.getContext('2d');

    function resizeCanvas() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    }

    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    canvas.addEventListener("mousedown", e => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      e.preventDefault();
    });

    canvas.addEventListener("mouseup", e => {
      dragging = false;
      e.preventDefault();
    });

    canvas.addEventListener("mouseleave", e => {
      dragging = false;
      e.preventDefault();
    });

    canvas.addEventListener("mousemove", e => {
      if (!dragging) return;
      let dx = e.clientX - lastX;
      let dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(dx + "," + dy);
      }
      e.preventDefault();
    });

    canvas.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("dragstart", e => e.preventDefault());

    canvas.addEventListener("touchstart", e => {
      if (e.touches.length === 1) {
        dragging = true;
        lastX = e.touches[0].clientX;
        lastY = e.touches[0].clientY;
      }
      e.preventDefault();
    });

    canvas.addEventListener("touchend", e => {
      dragging = false;
      e.preventDefault();
    });

    canvas.addEventListener("touchmove", e => {
      if (!dragging || e.touches.length !== 1) return;
      let dx = e.touches[0].clientX - lastX;
      let dy = e.touches[0].clientY - lastY;
      lastX = e.touches[0].clientX;
      lastY = e.touches[0].clientY;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(dx + "," + dy);
      }
      e.preventDefault();
    });

    setButtonState();
  </script>
</body>
</html>
"""

@app.before_request
def log_req():
    print(f"➡️  HTTP {request.method} {request.path}", flush=True)

@app.route("/viewer")
def viewer():
    return render_template_string(HTML_PAGE)

def generate_stream():
    global latest_frame
    print("🌊 generate_stream() started", flush=True)
    while True:
        frame = None
        with frame_lock:
            if latest_frame is not None:
                frame = latest_frame
        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                frame +
                b"\r\n"
            )
            print(f"📤 Sent frame ({len(frame)} bytes)", flush=True)
        time.sleep(DT)

@app.route("/video")
def video_feed():
    return Response(
        generate_stream(),
        status=200,
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"}
    )

def run_flask():
    print("🌐 Starting Flask on http://127.0.0.1:5000", flush=True)
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)

# Utility to reset simulation safely
def reset_simulation():
    print("🔄 Resetting simulation", flush=True)
    # Stop sim loop if running
    simulation_event.clear()
    # Reset state
    with data_lock:
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
    print("✅ Simulation reset", flush=True)

# ---------------- WebSocket for Camera ----------------
async def ws_handler(websocket):
    print("🌐 WebSocket client connected")
    try:
        async for msg in websocket:
            try:
                if msg == "SIM_START":
                    simulation_event.set()
                    print("▶️ Simulation started")
                    continue
                if msg == "SIM_STOP":
                    simulation_event.clear()
                    print("⏸️ Simulation stopped")
                    continue
                if msg == "SIM_TOGGLE":
                    if simulation_event.is_set():
                        simulation_event.clear()
                        print("⏸️ Simulation stopped (toggle)")
                    else:
                        simulation_event.set()
                        print("▶️ Simulation started (toggle)")
                    continue
                if msg == "SIM_RESET":
                    reset_simulation()
                    continue
                dx, dy = map(float, msg.split(","))
                mujoco.mjv_moveCamera(
                    model,
                    mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                    dx * 0.01,
                    dy * 0.01,
                    scene,
                    cam
                )
                print(f"🎮 Camera moved {dx},{dy}")
            except Exception as e:
                print("⚠️ Bad WS message:", msg, e)
    except Exception as e:
        print("❌ WS error:", e)

async def ws_main():
    async with websockets.serve(ws_handler, "0.0.0.0", 8765):
        print("🚀 WebSocket at ws://127.0.0.1:8765")
        await asyncio.Future()  # run forever

def start_ws():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(ws_main())

# ---------------- Simulation Loop (real-time) ----------------
def simulation_loop():
    print("🧠 simulation_loop starting...", flush=True)
    while True:
        # Block until simulation is requested
        simulation_event.wait()
        # Align sim time to wall clock
        t0 = time.time() - data.time
        while simulation_event.is_set():
            target_time = time.time() - t0
            # Step in small chunks to allow rendering to interleave
            with data_lock:
                steps = 0
                while data.time < target_time and steps < 10:
                    mujoco.mj_step(model, data)
                    steps += 1
            # Short sleep to avoid busy spin
            time.sleep(0.001)

# ---------------- Render Loop ----------------
def render_loop():
    global latest_frame
    print("🎞️ render_loop starting...", flush=True)

    # Get screen dimensions dynamically
    import tkinter as tk
    root = tk.Tk()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.destroy()

    # MuJoCo has framebuffer limitations, so we'll use a reasonable max size
    # and scale the image in the browser instead
    max_width = 1920
    max_height = 1080

    # Calculate aspect ratio preserving dimensions
    aspect_ratio = screen_width / screen_height
    if screen_width > max_width:
        WIDTH = max_width
        HEIGHT = int(max_width / aspect_ratio)
    elif screen_height > max_height:
        HEIGHT = max_height
        WIDTH = int(max_height * aspect_ratio)
    else:
        WIDTH = screen_width
        HEIGHT = screen_height

    # Ensure dimensions are even numbers (required by some renderers)
    WIDTH = (WIDTH // 2) * 2
    HEIGHT = (HEIGHT // 2) * 2

    print(f"🖥️ Screen dimensions: {screen_width}x{screen_height}")
    print(f"🎬 Render dimensions: {WIDTH}x{HEIGHT}", flush=True)

    # Ensure MuJoCo offscreen framebuffer is large enough
    try:
        model.vis.global_.offwidth = int(WIDTH)
        model.vis.global_.offheight = int(HEIGHT)
        mujoco.mj_forward(model, data)
    except Exception as e:
        print(f"⚠️ Could not set offscreen framebuffer: {e}", flush=True)

    try:
        renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
        print("✅ Renderer created", flush=True)
    except ValueError as e:
        print(f"❌ Renderer creation failed: {e}")
        print("🔄 Falling back to smaller dimensions...")
        # Fallback to smaller dimensions
        WIDTH, HEIGHT = 1024, 576
        try:
            model.vis.global_.offwidth = int(WIDTH)
            model.vis.global_.offheight = int(HEIGHT)
            mujoco.mj_forward(model, data)
        except Exception:
            pass
        renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
        print("✅ Fallback renderer created", flush=True)

    frame_id = 0
    while True:
        # Only render; simulation runs in its own thread
        with data_lock:
            renderer.update_scene(data, cam, opt)
            img = renderer.render()
        ok, jpg = cv2.imencode(".jpg", img[..., ::-1])
        if ok:
            with frame_lock:
                latest_frame = jpg.tobytes()
            if frame_id % 30 == 0:
                print(f"📤 Stored frame {frame_id} ({len(latest_frame)} bytes)", flush=True)
        frame_id += 1
        time.sleep(DT)

# ---------------- Main ----------------
if __name__ == "__main__":
    threading.Thread(target=run_flask, daemon=True).start()
    threading.Thread(target=start_ws, daemon=True).start()
    threading.Thread(target=simulation_loop, daemon=True).start()
    print("🚀 Open http://127.0.0.1:5000/viewer in your browser")
    render_loop()
