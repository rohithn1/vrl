from __future__ import annotations

import asyncio
import json
from typing import Any, Set

import websockets


async def _handle_ws(websocket, engine, clients: Set) -> None:
    """Handle a WebSocket connection; expects JSON messages with `type` and optional `payload`.

    Also registers the client for binary frame broadcasts.
    """
    clients.add(websocket)
    try:
        async for raw in websocket:
            # If incoming message is bytes, ignore (we only send binary frames)
            if isinstance(raw, (bytes, bytearray)):
                continue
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
    except Exception:
        pass
    finally:
        try:
            clients.remove(websocket)
        except KeyError:
            pass


def start_websocket_server(engine, host: str = "0.0.0.0", port: int = 8765) -> None:
    """Start an asyncio-based WebSocket server bound to the provided host/port.

    Exposes a thread-safe `engine` frame broadcaster that pushes binary frames
    to all connected websocket clients.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    clients: Set[websockets.WebSocketServerProtocol] = set()

    async def _run():
        async with websockets.serve(lambda ws: _handle_ws(ws, engine, clients), host, port, max_size=None):
            await asyncio.Future()

    # Provide a broadcaster to the engine that can be called from any thread
    def broadcast_bytes(data: bytes) -> None:
        async def _broadcast(payload: bytes):
            dead = []
            for ws in list(clients):
                try:
                    await ws.send(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                try:
                    clients.remove(ws)
                except KeyError:
                    pass
        try:
            asyncio.run_coroutine_threadsafe(_broadcast(data), loop)
        except RuntimeError:
            pass

    # Attach broadcaster
    try:
        engine.set_frame_broadcaster(broadcast_bytes)
    except Exception:
        pass

    loop.run_until_complete(_run()) 