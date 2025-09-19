from __future__ import annotations

import math
import os
import struct
import threading
import time
from typing import Optional, List, Dict, Any, Callable

import cv2
import mujoco
import numpy as np


class MuJoCoEngine:
    """Thread-safe MuJoCo engine that owns model/data/camera/scene/renderer and background loops.

    Responsibilities:
    - Load and swap scenes (XML) and maintain a joints metadata cache
    - Produce an MJPEG stream by rendering frames offscreen at the target FPS
    - Step physics in real time while simulation is marked running
    - Handle interaction commands (pick/drag, camera move/zoom) and temporary highlighting
    - Optionally broadcast raw RGB frames over WebSocket to reduce backend encoding overhead
    """

    JOINT_TYPES = ["free", "ball", "slide", "hinge"]

    def __init__(self, scene_path: Optional[str] = None, fps: int = 60, start_threads: bool = True) -> None:
        """Initialize the engine with the given scene and frames-per-second target.

        If `start_threads` is False, background threads are not started; caller can use
        `start_simulation_thread()` and `run_render_loop_forever()` to control threading
        (useful on macOS where OpenGL rendering may require the main thread).
        """
        self.fps = int(max(1, fps))
        self.dt = 1.0 / float(self.fps)

        # Locks and synchronization
        self.frame_lock = threading.Lock()
        self.data_lock = threading.Lock()
        self.simulation_event = threading.Event()

        # Render state
        self.WIDTH = 1280
        self.HEIGHT = 720
        self.latest_frame: Optional[bytes] = None
        self.renderer: Optional[mujoco.Renderer] = None
        self.render_recreate_renderer = False

        # Broadcaster for raw frames over WS (set by ws server)
        self._frame_broadcaster: Optional[Callable[[bytes], None]] = None

        # Interaction state
        self.perturb = mujoco.MjvPerturb()
        mujoco.mjv_defaultPerturb(self.perturb)
        self.object_drag_active = False

        # Highlight state
        self.highlight_body_id = -1
        self.highlighted_geom_ids: set[int] = set()
        self.saved_geom_rgba: Dict[int, np.ndarray] = {}
        self.highlight_expire_time = 0.0

        # Scene and model
        self.scene_path = self._resolve_initial_scene(scene_path)
        self.model: mujoco.MjModel = mujoco.MjModel.from_xml_path(self.scene_path)
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(self.model, maxgeom=10000)
        mujoco.mjv_defaultCamera(self.cam)
        mujoco.mjv_defaultOption(self.opt)
        mujoco.mj_forward(self.model, self.data)
        # Camera defaults for a sensible view
        self.cam.azimuth = 90
        self.cam.elevation = -20
        self.cam.distance = 3.0
        self.cam.lookat[:] = [0, 0, 0.5]

        # Joints cache (static info)
        self.joints_info: List[Dict[str, Any]] = []
        self._refresh_joint_cache()

        # Determine render dimensions and create an offscreen renderer
        self._init_render_dimensions()
        self._create_renderer()

        # Optionally start background threads
        if start_threads:
            self._start_background_threads()

    def _resolve_initial_scene(self, scene_path: Optional[str]) -> str:
        """Resolve which scene XML to load at startup.

        Resolution order (no directory walking):
        1) Explicit `scene_path` if provided and exists
        2) `robot_descriptions.go2_mj_description` scene.xml if importable
        3) MENAGERIE_DIR/unitree_go2/scene.xml
        4) MENAGERIE_DIR/unitree/go2/scene.xml
        5) project_root/mujoco_menagerie/unitree_go2/scene.xml
        6) project_root/mujoco_menagerie/unitree/go2/scene.xml
        Otherwise, raise FileNotFoundError instructing to set SCENE_PATH or MENAGERIE_DIR.
        """
        if scene_path and os.path.isfile(scene_path):
            return scene_path
        # Try robot_descriptions (optional dependency)
        try:
            from robot_descriptions import go2_mj_description  # type: ignore
            default_scene = os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml")
            if os.path.isfile(default_scene):
                return default_scene
        except Exception:
            pass
        # Paths based on MENAGERIE_DIR and project-root
        menagerie = os.environ.get("MENAGERIE_DIR")
        if not menagerie:
            menagerie = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "mujoco_menagerie"))
        candidates = [
            os.path.join(menagerie, "unitree_go2", "scene.xml"),
            os.path.join(menagerie, "unitree", "go2", "scene.xml"),
        ]
        for cand in candidates:
            if os.path.isfile(cand):
                return cand
        raise FileNotFoundError(
            "Unitree Go2 scene not found. Set SCENE_PATH to the scene.xml or MENAGERIE_DIR to the mujoco_menagerie root containing unitree_go2/scene.xml"
        )

    def _refresh_joint_cache(self) -> None:
        """Rebuild the static joints metadata cache for the current model."""
        self.joints_info = []
        for i in range(self.model.njnt):
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            jtype = self.JOINT_TYPES[int(self.model.jnt_type[i])]
            qpos_adr = int(self.model.jnt_qposadr[i])
            lower, upper = self.model.jnt_range[i]
            self.joints_info.append({
                "index": int(i),
                "name": jname,
                "type": jtype,
                "qpos_adr": qpos_adr,
                "lower": float(lower),
                "upper": float(upper),
            })

    def _init_render_dimensions(self) -> None:
        """Pick reasonable offscreen framebuffer dimensions with aspect preserved.

        Tries to approximate the original logic using a cap (1920x1080) without relying on tkinter.
        """
        max_width, max_height = 1920, 1080
        # Keep defaults unless environment overrides
        self.WIDTH = int(os.environ.get("MJ_WIDTH", 1280))
        self.HEIGHT = int(os.environ.get("MJ_HEIGHT", 720))
        self.WIDTH = min(self.WIDTH, max_width)
        self.HEIGHT = min(self.HEIGHT, max_height)
        self.WIDTH = (self.WIDTH // 2) * 2
        self.HEIGHT = (self.HEIGHT // 2) * 2
        try:
            self.model.vis.global_.offwidth = int(self.WIDTH)
            self.model.vis.global_.offheight = int(self.HEIGHT)
            mujoco.mj_forward(self.model, self.data)
        except Exception:
            pass

    def _create_renderer(self) -> None:
        """Create the offscreen renderer with a fallback size if necessary."""
        try:
            self.renderer = mujoco.Renderer(self.model, width=self.WIDTH, height=self.HEIGHT)
        except ValueError:
            self.WIDTH, self.HEIGHT = 1024, 576
            try:
                self.model.vis.global_.offwidth = int(self.WIDTH)
                self.model.vis.global_.offheight = int(self.HEIGHT)
                mujoco.mj_forward(self.model, self.data)
            except Exception:
                pass
            self.renderer = mujoco.Renderer(self.model, width=self.WIDTH, height=self.HEIGHT)

    def get_mjpeg_generator(self):
        """Yield an endless MJPEG stream. Sends a placeholder black frame until real frames are ready."""
        placeholder: Optional[bytes] = None
        while True:
            frame = None
            with self.frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame
            if frame is None:
                if placeholder is None:
                    # Create a small black placeholder scaled to configured dimensions
                    ph = np.zeros((max(2, self.HEIGHT), max(2, self.WIDTH), 3), dtype=np.uint8)
                    ok, jpg = cv2.imencode(".jpg", ph)
                    if ok:
                        placeholder = jpg.tobytes()
                frame = placeholder
            if frame is not None:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(self.dt)

    def list_scenes(self) -> List[Dict[str, str]]:
        """Discover scene XMLs under a local `mujoco_menagerie` directory, if present.

        Lookup order:
        - MENAGERIE_DIR env var if set
        - project_root/mujoco_menagerie (project root inferred from this file path)
        """
        scenes: List[Dict[str, str]] = []
        try:
            base = os.environ.get("MENAGERIE_DIR")
            if not base:
                # From app/services -> app -> backend -> project_root
                base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "mujoco_menagerie"))
            if os.path.isdir(base):
                for root, _dirs, files in os.walk(base):
                    for fname in files:
                        low = fname.lower()
                        if low.endswith(".xml") and ("scene" in low):
                            full = os.path.join(root, fname)
                            label = os.path.relpath(full, base)
                            scenes.append({"label": label, "path": full})
        except Exception:
            pass
        scenes.sort(key=lambda x: x["label"].lower())
        return scenes

    def get_joints_with_current(self) -> List[Dict[str, Any]]:
        """Return static joints info augmented with live qpos values."""
        with self.data_lock:
            result: List[Dict[str, Any]] = []
            for ji in self.joints_info:
                qpos_adr = ji.get("qpos_adr", -1)
                current = float(self.data.qpos[qpos_adr]) if (isinstance(qpos_adr, int) and 0 <= qpos_adr < self.model.nq) else None
                item = dict(ji)
                item["current"] = current
                result.append(item)
            return result

    def set_joint_value(self, joint_index: int, value: float) -> None:
        """Set a joint's qpos, clamped to its valid range if defined, then forward the model."""
        with self.data_lock:
            if 0 <= joint_index < self.model.njnt:
                qpos_adr = int(self.model.jnt_qposadr[joint_index])
                if 0 <= qpos_adr < self.model.nq:
                    lower, upper = self.model.jnt_range[joint_index]
                    if upper > lower:
                        value = max(float(lower), min(float(upper), value))
                    self.data.qpos[qpos_adr] = value
                    mujoco.mj_forward(self.model, self.data)
                    try:
                        mujoco.mjv_updateScene(self.model, self.data, self.opt, self.perturb, self.cam,
                                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
                    except Exception:
                        pass

    def set_scene(self, new_scene_path: str) -> bool:
        """Swap to a new scene and ask the render loop to rebuild the renderer."""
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

            self.simulation_event.clear()
            with self.data_lock:
                self.model = new_model
                self.data = new_data
                self.cam = new_cam
                self.opt = new_opt
                self.scene = new_scene
                self.scene_path = new_scene_path
                try:
                    self.model.vis.global_.offwidth = int(self.WIDTH)
                    self.model.vis.global_.offheight = int(self.HEIGHT)
                    mujoco.mj_forward(self.model, self.data)
                except Exception:
                    pass
                self._refresh_joint_cache()
                mujoco.mjv_defaultPerturb(self.perturb)
                self.object_drag_active = False
                self.render_recreate_renderer = True
            return True
        except Exception:
            return False

    def sim_start(self) -> None:
        """Mark simulation as running."""
        self.simulation_event.set()

    def sim_stop(self) -> None:
        """Pause simulation."""
        self.simulation_event.clear()

    def sim_toggle(self) -> None:
        """Toggle simulation running state."""
        if self.simulation_event.is_set():
            self.simulation_event.clear()
        else:
            self.simulation_event.set()

    def sim_reset(self) -> None:
        """Reset simulation state to defaults and forward the model."""
        self.simulation_event.clear()
        with self.data_lock:
            mujoco.mj_resetData(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)

    def handle_pointer_down(self, rx: float, ry: float, button: int) -> None:
        """Attempt object selection at normalized coords; activate perturb to translate/rotate if hit."""
        rely = 1.0 - float(ry)
        relx = float(rx)
        aspect = float(self.WIDTH) / float(self.HEIGHT)
        selpnt = np.zeros(3)
        geomid = np.array([-1], dtype=np.int32)
        skinid = np.array([-1], dtype=np.int32)
        with self.data_lock:
            try:
                mujoco.mjv_updateScene(self.model, self.data, self.opt, self.perturb, self.cam,
                                       mujoco.mjtCatBit.mjCAT_ALL, self.scene)
                mujoco.mjv_select(self.model, self.data, self.opt, aspect, relx, rely,
                                  self.scene, selpnt, geomid, skinid)
                sel_body = -1
                if skinid[0] >= 0 and self.model.nskin > int(skinid[0]):
                    sel_body = int(self.model.skin_bodyid[int(skinid[0])])
                elif geomid[0] >= 0:
                    sel_body = int(self.model.geom_bodyid[int(geomid[0])])
                if sel_body >= 0:
                    self.object_drag_active = True
                    self.perturb.select = sel_body
                    self.perturb.active = int(mujoco.mjtPertBit.mjPERT_ROTATE) if button == 2 else int(mujoco.mjtPertBit.mjPERT_TRANSLATE)
                    try:
                        mujoco.mjv_initPerturb(self.model, self.data, self.perturb)
                    except Exception:
                        pass
                else:
                    self.object_drag_active = False
            except Exception:
                self.object_drag_active = False

    def handle_pointer_up(self) -> None:
        """Deactivate active perturbation and clear selection state."""
        self.object_drag_active = False
        self.perturb.active = 0
        self.perturb.select = -1

    def handle_pointer_move(self, dx: float, dy: float) -> None:
        """Move selected body if dragging; otherwise rotate the camera."""
        if self.object_drag_active:
            with self.data_lock:
                try:
                    mujoco.mjv_movePerturb(self.model, self.data, mujoco.mjtMouse.mjMOUSE_MOVE_V,
                                           float(dx) * 0.01, float(dy) * 0.01, self.scene, self.cam, self.perturb)
                    mujoco.mjv_applyPerturbPose(self.model, self.data, self.perturb, 1)
                    mujoco.mj_forward(self.model, self.data)
                    mujoco.mjv_updateScene(self.model, self.data, self.opt, self.perturb, self.cam,
                                           mujoco.mjtCatBit.mjCAT_ALL, self.scene)
                except Exception:
                    pass
        else:
            mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                                   float(dx) * 0.01, float(dy) * 0.01, self.scene, self.cam)
            with self.data_lock:
                try:
                    mujoco.mjv_updateScene(self.model, self.data, self.opt, self.perturb, self.cam,
                                           mujoco.mjtCatBit.mjCAT_ALL, self.scene)
                except Exception:
                    pass

    def handle_zoom(self, delta: float) -> None:
        """Adjust camera distance using exponential scaling and refresh the scene."""
        with self.data_lock:
            try:
                scale = math.exp(float(delta) * 0.001)
                self.cam.distance = float(max(0.05, min(100.0, self.cam.distance * scale)))
                mujoco.mjv_updateScene(self.model, self.data, self.opt, self.perturb, self.cam,
                                       mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            except Exception:
                pass

    def highlight_joint_body_once(self, joint_index: int) -> None:
        """Highlight the geoms attached to the joint's body for a short duration (visual flash)."""
        with self.data_lock:
            try:
                if 0 <= joint_index < self.model.njnt:
                    body_id = int(self.model.jnt_bodyid[joint_index])
                    # Clear previous highlight immediately
                    for gid in list(self.highlighted_geom_ids):
                        if gid in self.saved_geom_rgba:
                            self.model.geom_rgba[gid] = self.saved_geom_rgba[gid]
                    self.highlighted_geom_ids.clear()
                    self.saved_geom_rgba.clear()
                    self.highlight_body_id = body_id
                    self.highlight_expire_time = time.time() + 1.0
            except Exception:
                pass

    def _simulation_loop(self) -> None:
        """Run physics steps in real time while the simulation event is set."""
        while True:
            self.simulation_event.wait()
            t0 = time.time() - self.data.time
            while self.simulation_event.is_set():
                target_time = time.time() - t0
                with self.data_lock:
                    steps = 0
                    while self.data.time < target_time and steps < 10:
                        mujoco.mj_step(self.model, self.data)
                        steps += 1
                time.sleep(0.001)

    def _render_loop(self) -> None:
        """Render frames, apply transient highlights, encode as JPEG, publish latest_frame, and broadcast raw frames."""
        frame_id = 0
        while True:
            if self.render_recreate_renderer:
                with self.data_lock:
                    try:
                        self.model.vis.global_.offwidth = int(self.WIDTH)
                        self.model.vis.global_.offheight = int(self.HEIGHT)
                        mujoco.mj_forward(self.model, self.data)
                    except Exception:
                        pass
                    try:
                        self.renderer = mujoco.Renderer(self.model, width=self.WIDTH, height=self.HEIGHT)
                    except Exception:
                        pass
                    self.render_recreate_renderer = False

            if not self.renderer:
                time.sleep(self.dt)
                continue

            with self.data_lock:
                # Apply highlight coloring if needed
                if self.highlight_body_id is not None and self.highlight_body_id >= 0:
                    try:
                        for gid in range(self.model.ngeom):
                            if int(self.model.geom_bodyid[gid]) == int(self.highlight_body_id):
                                if gid not in self.highlighted_geom_ids:
                                    self.saved_geom_rgba[gid] = np.copy(self.model.geom_rgba[gid])
                                    self.highlighted_geom_ids.add(gid)
                                self.model.geom_rgba[gid] = np.array([1.0, 1.0, 0.2, 1.0], dtype=np.float32)
                    except Exception:
                        pass
                if self.renderer:
                    self.renderer.update_scene(self.data, self.cam, self.opt)
                try:
                    mujoco.mjv_updateScene(self.model, self.data, self.opt, self.perturb, self.cam,
                                           mujoco.mjtCatBit.mjCAT_ALL, self.scene)
                except Exception:
                    pass
                img = self.renderer.render() if self.renderer else None
                # Restore original colors after rendering
                if self.highlighted_geom_ids:
                    try:
                        for gid in list(self.highlighted_geom_ids):
                            if gid in self.saved_geom_rgba:
                                self.model.geom_rgba[gid] = self.saved_geom_rgba[gid]
                        if time.time() >= self.highlight_expire_time:
                            self.highlighted_geom_ids.clear()
                            self.saved_geom_rgba.clear()
                            self.highlight_body_id = -1
                    except Exception:
                        pass
            if img is not None:
                # JPEG for MJPEG endpoint
                ok, jpg = cv2.imencode(".jpg", img[..., ::-1])
                if ok:
                    with self.frame_lock:
                        self.latest_frame = jpg.tobytes()
                # Raw RGB broadcast over WS
                if self._frame_broadcaster is not None:
                    rgb = img.copy()
                    if rgb.shape[-1] == 4:
                        rgb = rgb[..., :3]
                    # Ensure dtype and contiguity (Renderer should return uint8 RGB, but be robust)
                    try:
                        if rgb.dtype != np.uint8:
                            if np.issubdtype(rgb.dtype, np.floating):
                                max_val = float(np.max(rgb)) if rgb.size else 1.0
                                scale = 255.0 if max_val <= 1.0 else 1.0
                                rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
                            else:
                                rgb = rgb.astype(np.uint8, copy=False)
                        rgb = np.ascontiguousarray(rgb)
                    except Exception:
                        pass
                    h, w, c = rgb.shape
                    header = struct.pack("<IIII", w, h, c, frame_id)
                    try:
                        self._frame_broadcaster(header + rgb.tobytes())
                    except Exception:
                        pass
            frame_id += 1
            time.sleep(self.dt)

    def _start_background_threads(self) -> None:
        """Start the simulation and render threads as daemons."""
        threading.Thread(target=self._simulation_loop, name="sim-loop", daemon=True).start()
        threading.Thread(target=self._render_loop, name="render-loop", daemon=True).start()

    def start_simulation_thread(self) -> None:
        """Start only the simulation thread (render can be run on the main thread)."""
        threading.Thread(target=self._simulation_loop, name="sim-loop", daemon=True).start()

    def start_render_thread(self) -> None:
        """Start only the render thread."""
        threading.Thread(target=self._render_loop, name="render-loop", daemon=True).start()

    def run_render_loop_forever(self) -> None:
        """Run the render loop on the current thread (blocks forever)."""
        self._render_loop()

    def set_frame_broadcaster(self, broadcaster: Optional[Callable[[bytes], None]]) -> None:
        """Register a callback used to broadcast raw RGB frame bytes to websocket clients."""
        self._frame_broadcaster = broadcaster 