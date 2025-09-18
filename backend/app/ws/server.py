from __future__ import annotations

import asyncio
import json
from typing import Any

import websockets


async def _handle_ws(websocket, engine) -> None:
    """Handle a WebSocket connection; expects JSON messages with `type` and optional `payload`.

    Example messages:
    - {"type": "SIM_START"}
    - {"type": "SIM_STOP"}
    - {"type": "SET_SCENE", "payload": {"path": "/abs/path.xml"}}
    - {"type": "DOWN", "payload": {"rx": 0.5, "ry": 0.5, "button": 0}}
    - {"type": "UP"}
    - {"type": "MOVE", "payload": {"dx": 1, "dy": 2}}
    - {"type": "ZOOM", "payload": {"delta": 120}}
    - {"type": "SET_JOINT", "payload": {"index": 0, "value": 0.1}}
    - {"type": "HILITE", "payload": {"jointIndex": 3}}
    """
    try:
        async for raw in websocket:
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            if not isinstance(msg, dict) or "type" not in msg:
                continue
            mtype: str = msg.get("type")
            payload: dict[str, Any] = msg.get("payload") or {}

            if mtype == "SIM_START":
                engine.sim_start()
            elif mtype == "SIM_STOP":
                engine.sim_stop()
            elif mtype == "SIM_TOGGLE":
                engine.sim_toggle()
            elif mtype == "SIM_RESET":
                engine.sim_reset()
            elif mtype == "SET_SCENE":
                path = payload.get("path")
                if isinstance(path, str):
                    engine.set_scene(path)
            elif mtype == "SET_JOINT":
                idx = payload.get("index")
                val = payload.get("value")
                if isinstance(idx, int) and isinstance(val, (int, float)):
                    engine.set_joint_value(idx, float(val))
            elif mtype == "HILITE":
                jidx = payload.get("jointIndex")
                if isinstance(jidx, int):
                    engine.highlight_joint_body_once(jidx)
            elif mtype == "DOWN":
                rx = payload.get("rx")
                ry = payload.get("ry")
                button = payload.get("button", 0)
                if isinstance(rx, (int, float)) and isinstance(ry, (int, float)):
                    engine.handle_pointer_down(float(rx), float(ry), int(button))
            elif mtype == "UP":
                engine.handle_pointer_up()
            elif mtype == "MOVE":
                dx = payload.get("dx")
                dy = payload.get("dy")
                if isinstance(dx, (int, float)) and isinstance(dy, (int, float)):
                    engine.handle_pointer_move(float(dx), float(dy))
            elif mtype == "ZOOM":
                delta = payload.get("delta")
                if isinstance(delta, (int, float)):
                    engine.handle_zoom(float(delta))
            # No responses needed for now; could send acks or state later
    except Exception:
        pass


def start_websocket_server(engine, host: str = "0.0.0.0", port: int = 8765) -> None:
    """Start an asyncio-based WebSocket server bound to the provided host/port.

    This call blocks the current thread and runs forever. It should be invoked
    in a dedicated daemon thread from the Flask app factory.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def _run():
        async with websockets.serve(lambda ws: _handle_ws(ws, engine), host, port):
            await asyncio.Future()

    loop.run_until_complete(_run()) 