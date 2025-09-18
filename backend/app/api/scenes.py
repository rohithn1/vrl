from __future__ import annotations

from flask import Blueprint, jsonify, request, current_app

bp = Blueprint("scenes", __name__)


@bp.get("/scenes")
def list_scenes():  # type: ignore[func-returns-value]
    """List available scene XML files discovered in the repo's mujoco_menagerie."""
    engine = current_app.config["engine"]
    return jsonify(engine.list_scenes())


@bp.post("/scenes/select")
def select_scene():  # type: ignore[func-returns-value]
    """Swap the current scene to the provided path.

    Expects JSON body: { "path": "/abs/path/to/scene.xml" }
    """
    engine = current_app.config["engine"]
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    if not isinstance(path, str):
        return {"ok": False, "error": "missing path"}, 400
    ok = engine.set_scene(path)
    return ({"ok": True} if ok else ({"ok": False, "error": "failed to load scene"}, 400)) 