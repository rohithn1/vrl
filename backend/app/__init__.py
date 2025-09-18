from __future__ import annotations

import os
import threading
from flask import Flask
from flask_cors import CORS

from .services.mujoco_engine import MuJoCoEngine
from .api.streams import bp as streams_bp
from .api.joints import bp as joints_bp
from .api.scenes import bp as scenes_bp
from .api.sim import bp as sim_bp
from .ws.server import start_websocket_server


def create_app(config: dict | None = None) -> Flask:
    """Create and configure the Flask application.

    - Instantiates a single `MuJoCoEngine` shared across all routes and the WS server.
    - Registers API blueprints for MJPEG video, joints, scenes, and sim control endpoints.
    - Starts the WebSocket server in a background daemon thread.
    - Enables CORS for /api/* to allow a dev frontend on a different origin.
    """
    app = Flask(__name__)

    # Load defaults, then user config
    app.config.setdefault("FPS", int(os.environ.get("MJ_FPS", 60)))
    app.config.setdefault("WS_HOST", os.environ.get("WS_HOST", "0.0.0.0"))
    app.config.setdefault("WS_PORT", int(os.environ.get("WS_PORT", 8765)))
    app.config.setdefault("HTTP_HOST", os.environ.get("HTTP_HOST", "0.0.0.0"))
    app.config.setdefault("HTTP_PORT", int(os.environ.get("HTTP_PORT", 5050)))
    app.config.setdefault("SCENE_PATH", os.environ.get("SCENE_PATH", ""))
    app.config.setdefault("FRONTEND_ORIGIN", os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173"))

    if config:
        app.config.update(config)

    # Enable CORS for API endpoints (dev-friendly)
    CORS(app, resources={r"/api/*": {"origins": app.config["FRONTEND_ORIGIN"]}})

    # Create the simulation/render engine singleton WITHOUT starting threads here
    engine = MuJoCoEngine(scene_path=app.config.get("SCENE_PATH") or None,
                          fps=int(app.config.get("FPS", 60)),
                          start_threads=False)
    app.config["engine"] = engine

    # Start simulation thread; render loop should run on main thread in wsgi.py
    engine.start_simulation_thread()

    # Register API blueprints with /api prefix
    app.register_blueprint(streams_bp, url_prefix="/api")
    app.register_blueprint(joints_bp, url_prefix="/api")
    app.register_blueprint(scenes_bp, url_prefix="/api")
    app.register_blueprint(sim_bp, url_prefix="/api")

    # Start the WebSocket server that controls the engine
    ws_host = app.config["WS_HOST"]
    ws_port = int(app.config["WS_PORT"])

    def _run_ws():
        start_websocket_server(engine, host=ws_host, port=ws_port)

    ws_thread = threading.Thread(target=_run_ws, name="ws-server", daemon=True)
    ws_thread.start()
    app.config["ws_thread"] = ws_thread

    @app.get("/api/health")
    def health():  # type: ignore[func-returns-value]
        """Simple health endpoint to verify the HTTP server is up."""
        return {"status": "ok", "fps": engine.fps}

    @app.get("/api/meta")
    def meta():  # type: ignore[func-returns-value]
        """Return small metadata the frontend can use (e.g., WS URL, FPS)."""
        ws_url = f"ws://{ws_host}:{ws_port}"
        return {"ws_url": ws_url, "fps": engine.fps}

    return app 