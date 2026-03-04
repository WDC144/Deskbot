from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from pc_brain.brain import DeskBotBrain, BrainConfig

APP_DIR = Path(__file__).resolve().parent
UI_DIR = APP_DIR / "ui"
TTS_DIR = APP_DIR / "tts_out"
TTS_DIR.mkdir(exist_ok=True)

app = FastAPI()

# Optional: make / go to /ui
@app.get("/")
async def root():
    return RedirectResponse(url="/ui")

app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")
app.mount("/tts", StaticFiles(directory=TTS_DIR), name="tts")

clients: Set[WebSocket] = set()
lock = asyncio.Lock()

# Shared UI state (set by touchscreen buttons)
_UI_STATE: Dict[str, Any] = {
    "muted": False,
    "vibe": "chill",  # "hype" or "chill"
}

def get_ui_state() -> Dict[str, Any]:
    return dict(_UI_STATE)

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    async with lock:
        clients.add(ws)

    try:
        while True:
            txt = await ws.receive_text()
            # Expect JSON strings from UI
            try:
                import json
                msg = json.loads(txt)
            except Exception:
                continue

            t = msg.get("type")
            if t == "mute":
                _UI_STATE["muted"] = bool(msg.get("value", False))
            elif t == "mode":
                # "hype" or "chill" or "neutral"
                val = str(msg.get("value", "chill")).lower()
                if val in ("hype", "chill"):
                    _UI_STATE["vibe"] = val

    except WebSocketDisconnect:
        async with lock:
            clients.discard(ws)
    except Exception:
        async with lock:
            clients.discard(ws)

async def broadcast(msg: Dict[str, Any]) -> None:
    async with lock:
        current = list(clients)

    dead: list[WebSocket] = []
    for ws in current:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)

    if dead:
        async with lock:
            for ws in dead:
                clients.discard(ws)

# ---- Brain integration ----
brain: DeskBotBrain | None = None

@app.on_event("startup")
async def startup_event():
    global brain

    loop = asyncio.get_running_loop()

    def emit_packet(pkt: Dict[str, Any]) -> None:
        # Called from background threads; schedule broadcast on FastAPI loop
        asyncio.run_coroutine_threadsafe(broadcast(pkt), loop)

    brain = DeskBotBrain(
        ui_state_getter=get_ui_state,
        emit_packet=emit_packet,
        tts_out_dir=TTS_DIR,
        cfg=BrainConfig(camera_index=0),
    )
    brain.start()
    print("[Server] Brain started. Hotkeys: W=win, L=loss. Smile trigger enabled.")

@app.on_event("shutdown")
async def shutdown_event():
    global brain
    if brain:
        brain.stop()
        brain = None

# ---- Optional test endpoint ----
@app.get("/test/{mode}")
async def test_push(mode: str):
    pkt = {
        "ts": "now",
        "emotion": {"label": "neutral", "confidence": 0.5},
        "policy": {"tease_ok": True},
        "response": {"text": f"Test push: {mode}", "style": "test"},
        "screen": {"mode": mode, "subtitle": f"Mode: {mode}"},
        "audio": {"url": ""},
    }
    await broadcast(pkt)
    return {"ok": True, "clients": len(clients)}
