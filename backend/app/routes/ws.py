"""WebSockets: /ws/kiosk (webcam frames <-> receptionist) and /ws/events (live dashboard feed)."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..services.kiosk import KioskSession

router = APIRouter()
log = logging.getLogger("app.ws")


@router.websocket("/ws/kiosk")
async def kiosk(ws: WebSocket):
    await ws.accept()
    app = ws.app
    ctx = app.state.ctx
    if ctx.engine is None:
        await ws.send_json({"type": "error", "message": "Face models are not loaded on the server."})
        await ws.close()
        return
    liveness = ws.query_params.get("liveness", "1") != "0"

    async def send(msg: dict) -> None:
        await ws.send_json(msg)

    session = KioskSession(ctx, send, liveness_required=liveness)
    app.state.kiosks.add(session)
    await session.reset()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.on_frame(msg["bytes"])
            elif msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "say":
                    await session.on_text(str(data.get("text", "")))
                elif data.get("type") == "reset":
                    await session.reset()
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("kiosk socket error")
    finally:
        app.state.kiosks.remove(session)


@router.websocket("/ws/events")
async def events(ws: WebSocket):
    await ws.accept()
    hub = ws.app.state.ctx.hub
    q = hub.subscribe()
    try:
        while True:
            event = await q.get()
            await ws.send_json(event)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass  # browser closed the tab, or the server is shutting down (Ctrl-C)
    finally:
        hub.unsubscribe(q)
