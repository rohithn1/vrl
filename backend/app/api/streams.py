from __future__ import annotations

from flask import Blueprint, Response, current_app

bp = Blueprint("streams", __name__)


@bp.get("/video")
def mjpeg_stream():  # type: ignore[func-returns-value]
    """Serve an MJPEG multipart stream from the shared MuJoCoEngine instance."""
    engine = current_app.config["engine"]
    return Response(
        engine.get_mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
    ) 