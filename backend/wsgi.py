from __future__ import annotations

import threading

from app import create_app

app = create_app()
engine = app.config["engine"]

if __name__ == "__main__":
    def _run_http():
        host = app.config.get("HTTP_HOST", "0.0.0.0")
        port = int(app.config.get("HTTP_PORT", 5050))
        app.run(host=host, port=port, threaded=True, use_reloader=False)

    http_thread = threading.Thread(target=_run_http, name="flask-http", daemon=True)
    http_thread.start()

    # Run render loop on the main thread to satisfy macOS/OpenGL requirements
    engine.run_render_loop_forever() 