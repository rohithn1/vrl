import time
import threading
import cv2
import mujoco
import numpy as np
import math
from flask import Flask, Response, render_template_string, request, jsonify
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
# Object interaction state
perturb = mujoco.MjvPerturb()
mujoco.mjv_defaultPerturb(perturb)
object_drag_active = False
renderer = None
render_recreate_renderer = False

# Highlight state
highlight_body_id = -1
highlighted_geom_ids = set()
saved_geom_rgba = {}
highlight_expire_time = 0.0

# Joint cache
JOINT_TYPES = ["free", "ball", "slide", "hinge"]
joints_info = []

print("🔧 Loading model...", flush=True)
# Prefer a scene from mujoco_menagerie if available
MENAGERIE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "mujoco_menagerie"))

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

# Initialize joints cache for the initial model
joints_info = []  # reset explicitly in case of reloads
for i in range(model.njnt):
    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    jtype = JOINT_TYPES[int(model.jnt_type[i])]
    qpos_adr = int(model.jnt_qposadr[i])
    lower, upper = model.jnt_range[i]
    joints_info.append({
        "index": int(i),
        "name": jname,
        "type": jtype,
        "qpos_adr": qpos_adr,
        "lower": float(lower),
        "upper": float(upper),
    })

# Camera defaults
cam.azimuth = 90
cam.elevation = -20
cam.distance = 3.0
cam.lookat[:] = [0, 0, 0.5]

# ---------------- Flask App ----------------
app = Flask(__name__)

# Utility: list scene xmls from mujoco_menagerie
MENAGERIE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "mujoco_menagerie"))

def find_scene_xmls():
    scene_files = []
    try:
        if os.path.isdir(MENAGERIE_DIR):
            for root, dirs, files in os.walk(MENAGERIE_DIR):
                for fname in files:
                    low = fname.lower()
                    if low.endswith(".xml") and ("scene" in low):
                        full = os.path.join(root, fname)
                        label = os.path.relpath(full, MENAGERIE_DIR)
                        scene_files.append({"label": label, "path": full})
    except Exception:
        pass
    scene_files.sort(key=lambda x: x["label"].lower())
    return scene_files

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
      touch-action: none;
      overscroll-behavior: none;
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
    #sceneSelect {
      position: absolute;
      top: 16px;
      left: 204px;
      z-index: 20;
      padding: 8px 10px;
      border: none;
      border-radius: 8px;
      background: rgba(255,255,255,0.9);
      color: #111;
      font-size: 14px;
      font-weight: 600;
      box-shadow: 0 2px 8px rgba(0,0,0,0.3);
      max-width: 40vw;
    }
    #sceneSelect[disabled] {
      opacity: 0.6;
      cursor: not-allowed;
    }
    /* Joints panel */
    #jointsPanel {
      position: absolute;
      top: 60px;
      right: 16px;
      z-index: 20;
      max-height: 60vh;
      width: 520px;
      overflow-y: auto;
      overflow-x: hidden;
      padding: 8px;
      border-radius: 8px;
      background: rgba(0,0,0,0.55);
      color: #fff;
      backdrop-filter: blur(4px);
      box-shadow: 0 2px 8px rgba(0,0,0,0.3);
      font-size: 12px;
      scrollbar-width: thin; /* Firefox */
      scrollbar-color: rgba(255,255,255,0.35) transparent;
    }
    #jointsPanel::-webkit-scrollbar { width: 8px; }
    #jointsPanel::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.35); border-radius: 8px; }
    #jointsPanel::-webkit-scrollbar-track { background: transparent; }
    #jointsPanel .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", \"Courier New\", monospace; }
    #jointSliders { margin-top: 8px; }
    .sliderRow { display: grid; grid-template-columns: 1fr 64px 160px 64px; align-items: center; gap: 8px; padding: 4px 0; border-bottom: 1px solid rgba(255,255,255,0.1); }
    .sliderRow input[type=range] { width: 100%; cursor: pointer; }
    .sliderRow .mono { text-align: right; }
  </style>
</head>
<body>
  <div class="container">
    <img id="video" src="/video" alt="stream">
    <div id="jointsPanel">
      <div id="jointSliders"></div>
    </div>
    <canvas id="overlay"></canvas>
    <button id="simulateBtn" disabled>Start</button>
    <button id="resetBtn" disabled>Reset</button>
    <select id="sceneSelect" disabled></select>
  </div>
  <script>
    let ws = new WebSocket("ws://127.0.0.1:8765");
    let dragging = false;
    let lastX, lastY;
    let simRunning = false;
    const currentScenePath = {{ current_scene | tojson }};
    const fps = {{ fps }};

    let uiInitialized = false;

    const canvas = document.getElementById('overlay');
    const imgEl = document.getElementById('video');
    const btn = document.getElementById('simulateBtn');
    const resetBtn = document.getElementById('resetBtn');
    const sceneSelect = document.getElementById('sceneSelect');
    // removed table body; only sliders are shown
    const slidersContainer = document.getElementById('jointSliders');
    let jointsTimer = null;
    let pinchStartDist = null; // for touch screens
    let gestureLastScale = null; // for trackpad pinch (WebKit gesture)
    const activeSliderIds = new Set();

    function renderJoints(rows) {
      // table removed; no-op
    }

    function maybeInitSliders(rows) {
      if (!Array.isArray(rows)) return;
      const targets = rows.filter(j => j.type === 'hinge' || j.type === 'slide');
      const existing = slidersContainer.querySelectorAll('.sliderRow');
      if (uiInitialized && existing.length === targets.length) return;
      const frag = document.createDocumentFragment();
      for (const j of targets) {
        const row = document.createElement('div');
        row.className = 'sliderRow';
        const label = document.createElement('div');
        label.textContent = j.name ?? '';
        label.className = 'label';
        label.style.cursor = 'pointer';
        label.title = 'Highlight this joint body';
        const type = document.createElement('div');
        type.className = 'mono';
        type.textContent = j.type ?? '';
        const input = document.createElement('input');
        input.type = 'range';
        const lower = Number.isFinite(j.lower) ? j.lower : -Math.PI;
        const upper = Number.isFinite(j.upper) ? j.upper : Math.PI;
        input.min = lower;
        input.max = upper;
        input.step = (upper - lower) / 200 || 0.001;
        input.value = (j.current != null) ? j.current : lower;
        input.dataset.index = j.index;
        const val = document.createElement('div');
        val.className = 'mono';
        val.textContent = (j.current != null) ? j.current.toFixed(4) : '';
        row.appendChild(label);
        row.appendChild(type);
        row.appendChild(input);
        row.appendChild(val);
        label.addEventListener('click', (e) => {
          if (ws.readyState === WebSocket.OPEN) ws.send(`HILITE,${j.index}`);
          e.stopPropagation();
        });
        frag.appendChild(row);
      }
      slidersContainer.replaceChildren(frag);
      bindSliderEvents();
      uiInitialized = true;
    }

    async function fetchJoints() {
      try {
        const res = await fetch('/joints', { cache: 'no-store' });
        const rows = await res.json();
        maybeInitSliders(rows);
        // Update slider values live without rebuilding DOM for smoother UI
        const sliderRows = slidersContainer.querySelectorAll('.sliderRow');
        for (const row of sliderRows) {
          const input = row.querySelector('input[type="range"]');
          const val = row.lastElementChild; // last col is value
          const type = row.children[1]; // second col is type
          if (!input || !val || !type) continue;
          const idx = Number(input.dataset.index);
          const j = rows.find(r => r.index === idx);
          if (!j) continue;
          type.textContent = j.type ?? '';
          if (activeSliderIds.has(`j-${idx}`)) continue; // don't overwrite while dragging
          if (typeof j.current === 'number' && !Number.isNaN(j.current)) {
            input.value = j.current;
            val.textContent = j.current.toFixed(4);
          }
        }
      } catch (e) {}
    }

    function ensureJointsPolling() {
      if (jointsTimer) return;
      const interval = Math.max(5, Math.floor(1000 / Math.max(1, fps || 60)));
      jointsTimer = setInterval(fetchJoints, interval);
    }

    async function loadScenes() {
      try {
        const res = await fetch('/scenes', { cache: 'no-store' });
        const scenes = await res.json();
        sceneSelect.innerHTML = '';
        for (const s of scenes) {
          const opt = document.createElement('option');
          opt.value = s.path;
          opt.textContent = s.label;
          if (s.path === currentScenePath) opt.selected = true;
          sceneSelect.appendChild(opt);
        }
      } catch (e) {
        console.error('Failed to load scenes', e);
      }
    }

    function setButtonState() {
      btn.textContent = simRunning ? 'Stop' : 'Start';
    }

    ws.addEventListener('open', () => {
      btn.disabled = false;
      resetBtn.disabled = false;
      sceneSelect.disabled = false;
      ensureJointsPolling();
      fetchJoints();
    });

    ws.addEventListener('close', () => {
      btn.disabled = true;
      resetBtn.disabled = true;
      sceneSelect.disabled = true;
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
      fetchJoints();
    });

    sceneSelect.addEventListener('change', () => {
      if (ws.readyState !== WebSocket.OPEN) return;
      const path = sceneSelect.value;
      ws.send('SET_SCENE,' + path);
      simRunning = false;
      setButtonState();
      uiInitialized = false; // force slider re-init for new scene
      // wait a bit for the new model to swap, then refresh
      setTimeout(fetchJoints, 400);
    });

    const ctx = canvas.getContext('2d');

    function resizeCanvas() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    }

    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    function relXY(e) {
      const rect = imgEl.getBoundingClientRect();
      const iw = imgEl.naturalWidth || rect.width;
      const ih = imgEl.naturalHeight || rect.height;
      const vw = rect.width;
      const vh = rect.height;
      const fit = (getComputedStyle(imgEl).objectFit || 'cover').toLowerCase();
      const scale = (fit === 'cover') ? Math.max(vw / iw, vh / ih) : Math.min(vw / iw, vh / ih);
      const dispW = iw * scale;
      const dispH = ih * scale;
      const offX = (vw - dispW) * 0.5;
      const offY = (vh - dispH) * 0.5;
      const px = (e.clientX - rect.left) - offX;
      const py = (e.clientY - rect.top) - offY;
      const u = Math.max(0, Math.min(1, px / dispW));
      const v = Math.max(0, Math.min(1, py / dispH));
      return [u, v];
    }

    canvas.addEventListener("mousedown", e => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      const [rx, ry] = relXY(e);
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(`DOWN,${rx},${ry},${e.button}`);
      }
      e.preventDefault();
    });

    canvas.addEventListener("mouseup", e => {
      dragging = false;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send('UP');
      }
      e.preventDefault();
    });

    canvas.addEventListener("mouseleave", e => {
      dragging = false;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send('UP');
      }
      e.preventDefault();
    });

    canvas.addEventListener("mousemove", e => {
      if (!dragging) return;
      let dx = e.clientX - lastX;
      let dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(`MOVE,${dx},${dy}`);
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
        const rect = canvas.getBoundingClientRect();
        const rx = (lastX - rect.left) / rect.width;
        const ry = (lastY - rect.top) / rect.height;
        if (ws.readyState === WebSocket.OPEN) ws.send(`DOWN,${rx},${ry},0`);
        pinchStartDist = null;
      } else if (e.touches.length === 2) {
        dragging = false;
        const dx = e.touches[1].clientX - e.touches[0].clientX;
        const dy = e.touches[1].clientY - e.touches[0].clientY;
        pinchStartDist = Math.hypot(dx, dy);
      }
      e.preventDefault();
    });

    canvas.addEventListener("touchend", e => {
      if (e.touches.length === 0) dragging = false;
      if (e.touches.length < 2) pinchStartDist = null;
      if (ws.readyState === WebSocket.OPEN) ws.send('UP');
      e.preventDefault();
    });

    canvas.addEventListener("touchmove", e => {
      if (e.touches.length === 2) {
        const dx = e.touches[1].clientX - e.touches[0].clientX;
        const dy = e.touches[1].clientY - e.touches[0].clientY;
        const dist = Math.hypot(dx, dy);
        if (pinchStartDist != null) {
          const delta = (pinchStartDist - dist) * 2.0; // positive -> pinch in -> zoom out
          if (ws.readyState === WebSocket.OPEN) {
            ws.send('ZOOM,' + delta);
          }
        }
        pinchStartDist = dist;
      } else if (dragging && e.touches.length === 1) {
        let dx = e.touches[0].clientX - lastX;
        let dy = e.touches[0].clientY - lastY;
        lastX = e.touches[0].clientX;
        lastY = e.touches[0].clientY;
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(`MOVE,${dx},${dy}`);
        }
      }
      e.preventDefault();
    });

    // Zoom via wheel (mouse scroll) and trackpad pinch (wheel event)
    // Use a window-level wheel listener so the event isn't swallowed by the image overlay
    window.addEventListener('wheel', e => {
      if (ws.readyState !== WebSocket.OPEN) return;
      // Ignore wheel events inside joints panel so it scrolls instead of zooming
      const jp = document.getElementById('jointsPanel');
      if (jp && (e.target === jp || jp.contains(e.target))) return;
      e.preventDefault();
      // Normalize delta; ctrlKey often indicates pinch-zoom on trackpads
      let delta = e.deltaY || 0;
      if (e.deltaMode === 1) delta *= 16; // DOM_DELTA_LINE -> approx pixels
      else if (e.deltaMode === 2) delta *= 120; // DOM_DELTA_PAGE
      if (e.ctrlKey) delta *= 2.0; // amplify pinch
      ws.send('ZOOM,' + delta);
    }, { passive: false });

    // WebKit gesture events (Safari macOS trackpad pinch)
    window.addEventListener('gesturestart', e => {
      e.preventDefault();
      gestureLastScale = e.scale || 1;
    }, { passive: false });
    window.addEventListener('gesturechange', e => {
      if (ws.readyState !== WebSocket.OPEN) return;
      const jp = document.getElementById('jointsPanel');
      if (jp && (e.target === jp || jp.contains(e.target))) return;
      e.preventDefault();
      // scale > 1 -> zoom in, < 1 -> zoom out; convert to a delta-like value
      const scale = e.scale || 1;
      if (gestureLastScale != null) {
        const deltaScale = scale - gestureLastScale;
        const delta = -deltaScale * 500; // tune factor to feel similar to wheel
        ws.send('ZOOM,' + delta);
      }
      gestureLastScale = scale;
    }, { passive: false });
    window.addEventListener('gestureend', () => { gestureLastScale = null; }, { passive: true });

    function bindSliderEvents() {
      const sliderRows = slidersContainer.querySelectorAll('.sliderRow');
      for (const row of sliderRows) {
        const input = row.querySelector('input[type="range"]');
        const val = row.querySelector('.mono');
        if (!input || !val) continue;
        const idx = Number(input.dataset.index);
        const sliderId = `j-${idx}`;

        // Ensure native dragging works
        input.style.touchAction = 'auto';
        input.style.pointerEvents = 'auto';

        const send = () => {
          const v = parseFloat(input.value);
          val.textContent = Number.isFinite(v) ? v.toFixed(4) : '';
          if (ws.readyState === WebSocket.OPEN) ws.send(`SET_JOINT,${idx},${v}`);
        };

        // Native drag emits input continuously; use it
        input.addEventListener('input', send);
        input.addEventListener('change', send);

        // Restore robust pointer-driven dragging so zoom works and sliders still drag smoothly
        input.addEventListener('pointerdown', e => {
          activeSliderIds.add(sliderId);
          try { input.setPointerCapture(e.pointerId); } catch (_) {}
          send();
        });
        input.addEventListener('pointermove', e => {
          if (!activeSliderIds.has(sliderId)) return;
          send();
        });
        const endDrag = e => {
          activeSliderIds.delete(sliderId);
          try { input.releasePointerCapture(e.pointerId); } catch (_) {}
        };
        input.addEventListener('pointerup', endDrag);
        input.addEventListener('pointercancel', endDrag);
        input.addEventListener('lostpointercapture', endDrag);

        // Also track mouse/touch for broader compatibility
        input.addEventListener('mousedown', () => { activeSliderIds.add(sliderId); });
        input.addEventListener('mouseup', () => { activeSliderIds.delete(sliderId); });
        input.addEventListener('mouseleave', () => { activeSliderIds.delete(sliderId); });
        input.addEventListener('touchstart', () => { activeSliderIds.add(sliderId); }, { passive: true });
        input.addEventListener('touchend', () => { activeSliderIds.delete(sliderId); }, { passive: true });
        input.addEventListener('touchcancel', () => { activeSliderIds.delete(sliderId); }, { passive: true });
      }
    }

    setButtonState();
    loadScenes();
    ensureJointsPolling();
    fetchJoints();
  </script>
</body>
</html>
"""

@app.before_request
def log_req():
    # print(f"➡️  HTTP {request.method} {request.path}", flush=True)
    return None

@app.route("/viewer")
def viewer():
    return render_template_string(HTML_PAGE, current_scene=scene_path, fps=FPS)

@app.route("/scenes")
def list_scenes():
    return jsonify(find_scene_xmls())

@app.route("/joints")
def list_joints():
    # Return latest joint info with live 'current' values
    with data_lock:
        result = []
        for ji in joints_info:
            qpos_adr = ji.get("qpos_adr", -1)
            current_value = float(data.qpos[qpos_adr]) if (isinstance(qpos_adr, int) and 0 <= qpos_adr < model.nq) else None
            item = dict(ji)
            item["current"] = current_value
            result.append(item)
        return jsonify(result)

def generate_stream():
    global latest_frame
    # print("🌊 generate_stream() started", flush=True)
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
            # print(f"📤 Sent frame ({len(frame)} bytes)", flush=True)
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
    app.run(host="0.0.0.0", port=5050, threaded=True, use_reloader=False)

# Utility to reset simulation safely
def reset_simulation():
    # print("🔄 Resetting simulation", flush=True)
    simulation_event.clear()
    # Reset state
    with data_lock:
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
    # print("✅ Simulation reset", flush=True)

# Load a new scene and safely rebuild model/data/scene/camera
def load_scene(new_scene_path: str) -> bool:
    global model, data, scene, cam, opt, render_recreate_renderer, scene_path, object_drag_active, joints_info
    # print(f"🆕 Requested scene: {new_scene_path}", flush=True)
    try:
        new_model = mujoco.MjModel.from_xml_path(new_scene_path)
        new_data = mujoco.MjData(new_model)
        new_cam = mujoco.MjvCamera()
        new_opt = mujoco.MjvOption()
        new_scene = mujoco.MjvScene(new_model, maxgeom=10000)
        mujoco.mjv_defaultCamera(new_cam)
        mujoco.mjv_defaultOption(new_opt)
        mujoco.mj_forward(new_model, new_data)
        new_cam.azimuth = 90
        new_cam.elevation = -20
        new_cam.distance = 3.0
        new_cam.lookat[:] = [0, 0, 0.5]

        # Pause simulation while swapping
        simulation_event.clear()
        with data_lock:
            model = new_model
            data = new_data
            cam = new_cam
            opt = new_opt
            scene = new_scene
            scene_path = new_scene_path
            try:
                model.vis.global_.offwidth = int(WIDTH)
                model.vis.global_.offheight = int(HEIGHT)
                mujoco.mj_forward(model, data)
            except Exception:
                pass
            # Refresh joint cache for the new model (without 'current')
            joints_info = []
            for i in range(model.njnt):
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                jtype = JOINT_TYPES[int(model.jnt_type[i])]
                qpos_adr = int(model.jnt_qposadr[i])
                lower, upper = model.jnt_range[i]
                joints_info.append({
                    "index": int(i),
                    "name": jname,
                    "type": jtype,
                    "qpos_adr": qpos_adr,
                    "lower": float(lower),
                    "upper": float(upper),
                })
            mujoco.mjv_defaultPerturb(perturb)
            object_drag_active = False
            # Ask render loop to recreate renderer with the new model
            render_recreate_renderer = True
        # print("✅ Scene loaded", flush=True)
        return True
    except Exception as e:
        print(f"❌ Failed to load scene: {e}", flush=True)
        return False

# ---------------- WebSocket for Camera ----------------
async def ws_handler(websocket):
    global object_drag_active, highlight_body_id, highlighted_geom_ids, saved_geom_rgba, highlight_expire_time
    # print("🌐 WebSocket client connected")
    try:
        async for msg in websocket:
            try:
                if msg == "SIM_START":
                    simulation_event.set()
                    # print("▶️ Simulation started")
                    continue
                if msg == "SIM_STOP":
                    simulation_event.clear()
                    # print("⏸️ Simulation stopped")
                    continue
                if msg == "SIM_TOGGLE":
                    if simulation_event.is_set():
                        simulation_event.clear()
                        # print("⏸️ Simulation stopped (toggle)")
                    else:
                        simulation_event.set()
                        # print("▶️ Simulation started (toggle)")
                    continue
                if msg == "SIM_RESET":
                    reset_simulation()
                    continue
                if msg.startswith("SET_SCENE,"):
                    path = msg.split(",", 1)[1]
                    load_scene(path)
                    continue
                if msg.startswith("HILITE,"):
                    # Message: HILITE,<joint_index>
                    try:
                        jidx = int(msg.split(",", 1)[1])
                    except Exception:
                        continue
                    with data_lock:
                        try:
                            # Map joint -> body via joint's body id
                            if 0 <= jidx < model.njnt:
                                bid = int(model.jnt_bodyid[jidx])
                                # Clear previous highlight immediately
                                for gid in list(highlighted_geom_ids):
                                    if gid in saved_geom_rgba:
                                        model.geom_rgba[gid] = saved_geom_rgba[gid]
                                highlighted_geom_ids.clear()
                                saved_geom_rgba.clear()
                                highlight_body_id = bid
                                highlight_expire_time = time.time() + 1.0
                        except Exception:
                            pass
                    continue
                if msg.startswith("DOWN,"):
                    parts = msg.split(",")
                    relx = float(parts[1])
                    rely = float(parts[2])
                    button = int(parts[3]) if len(parts) > 3 else 0
                    # MuJoCo expects origin at bottom-left: flip Y from DOM top-left origin
                    rely = 1.0 - rely
                    # Attempt object selection
                    aspect = float(WIDTH) / float(HEIGHT)
                    selpnt = np.zeros(3)
                    geomid = np.array([-1], dtype=np.int32)
                    skinid = np.array([-1], dtype=np.int32)
                    with data_lock:
                        try:
                            mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                            mujoco.mjv_select(model, data, opt, aspect, relx, rely, scene, selpnt, geomid, skinid)
                            sel_body = -1
                            if skinid[0] >= 0:
                                sid = int(skinid[0])
                                if model.nskin > sid:
                                    sel_body = int(model.skin_bodyid[sid])
                            elif geomid[0] >= 0:
                                gid = int(geomid[0])
                                sel_body = int(model.geom_bodyid[gid])
                            if sel_body >= 0:
                                object_drag_active = True
                                perturb.select = sel_body
                                # Right-click -> rotate, else translate
                                if button == 2:
                                    perturb.active = int(mujoco.mjtPertBit.mjPERT_ROTATE)
                                else:
                                    perturb.active = int(mujoco.mjtPertBit.mjPERT_TRANSLATE)
                                try:
                                    mujoco.mjv_initPerturb(model, data, perturb)
                                except Exception:
                                    pass
                                # print(f"🖱️ Selected body {sel_body} at {relx:.3f},{1.0 - rely:.3f}")
                            else:
                                object_drag_active = False
                                # print(f"ℹ️ No hit at {relx:.3f},{1.0 - rely:.3f} (geomid={geomid[0]}, skinid={skinid[0]})")
                        except Exception as e:
                            object_drag_active = False
                            # print("⚠️ Selection failed:", e)
                    continue
                if msg == "UP":
                    object_drag_active = False
                    perturb.active = 0
                    perturb.select = -1
                    continue
                if msg.startswith("ZOOM,"):
                    parts = msg.split(",")
                    delta = float(parts[1])
                    # Positive deltaY typically means scroll down -> zoom out. Flip sign so up/pinch-out zooms in.
                    with data_lock:
                        try:
                            # Exponential scaling feels better than linear. Tune sensitivity.
                            scale = math.exp((delta) * 0.001)
                            cam.distance = float(max(0.05, min(100.0, cam.distance * scale)))
                            mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                            print(f"🔍 Zoom delta={delta:.3f} scale={scale:.5f} dist={cam.distance:.4f}")
                        except Exception:
                            pass
                    continue
                if msg.startswith("SET_JOINT,"):
                    parts = msg.split(",")
                    try:
                        idx = int(parts[1])
                        value = float(parts[2])
                    except Exception:
                        continue
                    with data_lock:
                        try:
                            if 0 <= idx < model.njnt:
                                qpos_adr = int(model.jnt_qposadr[idx])
                                if 0 <= qpos_adr < model.nq:
                                    lower, upper = model.jnt_range[idx]
                                    # Clamp only if range is valid (upper > lower)
                                    if upper > lower:
                                        value = max(float(lower), min(float(upper), value))
                                    data.qpos[qpos_adr] = value
                                    mujoco.mj_forward(model, data)
                                    mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                        except Exception:
                            pass
                    continue
                if msg.startswith("MOVE,"):
                    parts = msg.split(",")
                    dx = float(parts[1])
                    dy = float(parts[2])
                    if object_drag_active:
                        with data_lock:
                            try:
                                mujoco.mjv_movePerturb(
                                    model,
                                    data,
                                    mujoco.mjtMouse.mjMOUSE_MOVE_V,
                                    dx * 0.01,
                                    dy * 0.01,
                                    scene,
                                    cam,
                                    perturb
                                )
                                mujoco.mjv_applyPerturbPose(model, data, perturb, 1)
                                mujoco.mj_forward(model, data)
                                mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                            except Exception as e:
                                # print("⚠️ Perturb move failed:", e)
                                pass
                    else:
                        # Fallback to camera move
                        mujoco.mjv_moveCamera(
                            model,
                            mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                            dx * 0.01,
                            dy * 0.01,
                            scene,
                            cam
                        )
                        with data_lock:
                            try:
                                mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                            except Exception:
                                pass
                    continue
                # Backward-compatible plain dx,dy camera messages
                if "," in msg:
                    dx, dy = map(float, msg.split(","))
                    mujoco.mjv_moveCamera(
                        model,
                        mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                        dx * 0.01,
                        dy * 0.01,
                        scene,
                        cam
                    )
                    with data_lock:
                        try:
                            mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                        except Exception:
                            pass
                    # print(f"🎮 Camera moved {dx},{dy}")
                    continue
            except Exception as e:
                # print("⚠️ Bad WS message:", msg, e)
                pass
    except Exception as e:
        # print("❌ WS error:", e)
        pass

async def ws_main():
    async with websockets.serve(ws_handler, "0.0.0.0", 8765):
        # print("�� WebSocket at ws://127.0.0.1:8765")
        await asyncio.Future()  # run forever

def start_ws():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(ws_main())

# ---------------- Simulation Loop (real-time) ----------------
def simulation_loop():
    # print("🧠 simulation_loop starting...", flush=True)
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
    global latest_frame, WIDTH, HEIGHT, renderer, render_recreate_renderer, highlighted_geom_ids, saved_geom_rgba, highlight_body_id, highlight_expire_time
    # print("🎞️ render_loop starting...", flush=True)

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

    # print(f"��️ Screen dimensions: {screen_width}x{screen_height}")
    # print(f"�� Render dimensions: {WIDTH}x{HEIGHT}", flush=True)

    # Ensure MuJoCo offscreen framebuffer is large enough
    try:
        model.vis.global_.offwidth = int(WIDTH)
        model.vis.global_.offheight = int(HEIGHT)
        mujoco.mj_forward(model, data)
    except Exception as e:
        # print(f"⚠️ Could not set offscreen framebuffer: {e}", flush=True)
        pass

    try:
        renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
        # print("✅ Renderer created", flush=True)
    except ValueError as e:
        # print(f"❌ Renderer creation failed: {e}")
        # print("🔄 Falling back to smaller dimensions...")
        # Fallback to smaller dimensions
        WIDTH, HEIGHT = 1024, 576
        try:
            model.vis.global_.offwidth = int(WIDTH)
            model.vis.global_.offheight = int(HEIGHT)
            mujoco.mj_forward(model, data)
        except Exception:
            pass
        renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
        # print("✅ Fallback renderer created", flush=True)

    frame_id = 0
    while True:
        # Allow renderer recreation when a new scene/model is loaded
        if render_recreate_renderer:
            with data_lock:
                try:
                    model.vis.global_.offwidth = int(WIDTH)
                    model.vis.global_.offheight = int(HEIGHT)
                    mujoco.mj_forward(model, data)
                except Exception:
                    pass
                try:
                    renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
                    # print("�� Renderer recreated", flush=True)
                except Exception as e:
                    # print(f"❌ Renderer recreate failed: {e}", flush=True)
                    pass
                render_recreate_renderer = False

        # Only render; simulation runs in its own thread
        with data_lock:
            # Apply highlight coloring if needed
            if highlight_body_id is not None and highlight_body_id >= 0:
                try:
                    # Iterate geoms and find those attached to the highlighted body
                    for gid in range(model.ngeom):
                        if int(model.geom_bodyid[gid]) == int(highlight_body_id):
                            if gid not in highlighted_geom_ids:
                                # Save original RGBA
                                saved_geom_rgba[gid] = np.copy(model.geom_rgba[gid])
                                highlighted_geom_ids.add(gid)
                            # Set a bright highlight color (e.g., yellow)
                            model.geom_rgba[gid] = np.array([1.0, 1.0, 0.2, 1.0], dtype=np.float32)
                except Exception:
                    pass
            renderer.update_scene(data, cam, opt)
            # Force scene update so geom_rgba changes are visible
            try:
                mujoco.mjv_updateScene(model, data, opt, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
            except Exception:
                pass
            img = renderer.render()
            # Restore original colors after rendering
            if highlighted_geom_ids:
                try:
                    for gid in list(highlighted_geom_ids):
                        if gid in saved_geom_rgba:
                            model.geom_rgba[gid] = saved_geom_rgba[gid]
                    # If expired, clear highlight state; else keep state for next frame flash
                    if time.time() >= highlight_expire_time:
                        highlighted_geom_ids.clear()
                        saved_geom_rgba.clear()
                        highlight_body_id = -1
                except Exception:
                    pass
        ok, jpg = cv2.imencode(".jpg", img[..., ::-1])
        if ok:
            with frame_lock:
                latest_frame = jpg.tobytes()
            # if frame_id % 30 == 0:
            #     print(f"📤 Stored frame {frame_id} ({len(latest_frame)} bytes)", flush=True)
        frame_id += 1
        time.sleep(DT)

# ---------------- Main ----------------
if __name__ == "__main__":
    threading.Thread(target=run_flask, daemon=True).start()
    threading.Thread(target=start_ws, daemon=True).start()
    threading.Thread(target=simulation_loop, daemon=True).start()
    # print("�� Open http://127.0.0.1:5000/viewer in your browser")
    render_loop()
