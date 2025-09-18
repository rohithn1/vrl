from __future__ import annotations

from flask import Blueprint, jsonify, current_app

bp = Blueprint("joints", __name__)


@bp.get("/joints")
def list_joints():  # type: ignore[func-returns-value]
    """Return joints metadata augmented with current qpos values."""
    engine = current_app.config["engine"]
    return jsonify(engine.get_joints_with_current()) 