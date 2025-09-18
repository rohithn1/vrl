from __future__ import annotations

from flask import Blueprint, jsonify, request, current_app

bp = Blueprint("sim", __name__)


@bp.post("/sim/start")
def sim_start():  # type: ignore[func-returns-value]
    """Start the simulation loop."""
    engine = current_app.config["engine"]
    engine.sim_start()
    return {"ok": True}


@bp.post("/sim/stop")
def sim_stop():  # type: ignore[func-returns-value]
    """Stop/pause the simulation loop."""
    engine = current_app.config["engine"]
    engine.sim_stop()
    return {"ok": True}


@bp.post("/sim/toggle")
def sim_toggle():  # type: ignore[func-returns-value]
    """Toggle the simulation loop running state."""
    engine = current_app.config["engine"]
    engine.sim_toggle()
    return {"ok": True}


@bp.post("/sim/reset")
def sim_reset():  # type: ignore[func-returns-value]
    """Reset simulation state to model defaults."""
    engine = current_app.config["engine"]
    engine.sim_reset()
    return {"ok": True}


@bp.post("/joints/set")
def set_joint():  # type: ignore[func-returns-value]
    """Set a joint to a specific value. Body: { "index": int, "value": float }"""
    engine = current_app.config["engine"]
    data = request.get_json(silent=True) or {}
    idx = data.get("index")
    val = data.get("value")
    if not isinstance(idx, int) or not isinstance(val, (int, float)):
        return {"ok": False, "error": "index(int) and value(float) required"}, 400
    engine.set_joint_value(int(idx), float(val))
    return {"ok": True}


@bp.post("/hilite")
def hilite():  # type: ignore[func-returns-value]
    """Temporarily highlight the body for a given joint index. Body: { "jointIndex": int }"""
    engine = current_app.config["engine"]
    data = request.get_json(silent=True) or {}
    jidx = data.get("jointIndex")
    if not isinstance(jidx, int):
        return {"ok": False, "error": "jointIndex(int) required"}, 400
    engine.highlight_joint_body_once(int(jidx))
    return {"ok": True} 