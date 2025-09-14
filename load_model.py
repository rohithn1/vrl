import time
import threading
import cv2
import mujoco
import numpy as np
from flask import Flask, Response, render_template_string, request
import asyncio
import websockets
from robot_descriptions import go2_mj_description

# ---------------- Config ----------------
FPS = 60
DT = 1.0 / FPS
WIDTH, HEIGHT = 640, 480

# ---------------- Globals ----------------
latest_frame = None
frame_lock = threading.Lock()

print("🔧 Loading model...", flush=True)
model = mujoco.MjModel.from_xml_path(go2_mj_description.MJCF_PATH)
model.opt.gravity[:] = 0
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
    body { margin:0; background:#000; display:flex; justify-content:center; align-items:center; height:100vh; }
    img { width:100vw; height:100vh; object-fit:contain; }
  </style>
</head>
<body>
  <img src="/video" alt="stream">
  <script>
    let ws = new WebSocket("ws://127.0.0.1:8765");
    let dragging = false;
    let lastX, lastY;

    document.addEventListener("mousedown", e => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    document.addEventListener("mouseup", () => dragging = false);
    document.addEventListener("mousemove", e => {
      if (!dragging) return;
      let dx = e.clientX - lastX;
      let dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(dx + "," + dy);
      }
    });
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

# ---------------- WebSocket for Camera ----------------
async def ws_handler(websocket):
    print("🌐 WebSocket client connected")
    try:
        async for msg in websocket:
            try:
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

# ---------------- Render Loop ----------------
def render_loop():
    global latest_frame
    print("🎞️ render_loop starting...", flush=True)
    renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
    print("✅ Renderer created", flush=True)

    frame_id = 0
    while True:
        mujoco.mj_step(model, data)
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
    print("🚀 Open http://127.0.0.1:5000/viewer in your browser")
    render_loop()
