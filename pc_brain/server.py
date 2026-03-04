from __future__ import annotations

import asyncio
import json
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import requests
import sounddevice as sd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pc_brain.hotkeys import start_hotkeys
from pc_brain.tts import TTS
from pc_brain.emotion_watcher import EmotionWatcher, EmotionWatcherConfig
from pc_brain.cosmos_client import CosmosVLLMClient, CosmosReply
from pc_brain.stt import WhisperSTT, STTConfig

# =========================
# Paths / config
# =========================
APP_DIR = Path(__file__).resolve().parent
UI_DIR = APP_DIR / "ui"
TTS_DIR = APP_DIR / "tts_out"
TTS_DIR.mkdir(exist_ok=True)

EMO_MODEL_PATH = APP_DIR / "models" / "emotion-ferplus-8.onnx"

# Cosmos vLLM server (Docker mapped: host 8001 -> container 8000)
COSMOS_BASE_URL = "http://localhost:8001"
COSMOS_MODEL = "nvidia/Cosmos-Reason2-2B"

# Voice / PTT
VOICE_MIC_DEVICE = 35  # your Yeti WASAPI index
MIN_PEAK = 0.002

AUTO_RESET_DEFAULT = 4.0
AUTO_RESET_SAD = 6.0

ALLOWED_MODES = [
    "neutral",
    "happy",
    "laughing",
    "angry",
    "sad",
    "surprised",
    "sleepy",
    "blushing",
    "hype",
    "worried",
    "blink",
    "thinking",
]

LAST_MIC_WAV = TTS_DIR / "ptt_last_mic.wav"

# =========================
# FastAPI app
# =========================
app = FastAPI()
app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")
app.mount("/tts", StaticFiles(directory=TTS_DIR), name="tts")


@app.get("/")
async def root():
    return RedirectResponse(url="/ui/")


# =========================
# WebSocket clients
# =========================
clients: Set[WebSocket] = set()
lock = asyncio.Lock()
SERVER_LOOP: asyncio.AbstractEventLoop | None = None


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


def push_from_thread(msg: Dict[str, Any]) -> None:
    if SERVER_LOOP is None:
        print("[server] loop not ready; dropping message")
        return
    asyncio.run_coroutine_threadsafe(broadcast(msg), SERVER_LOOP)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    async with lock:
        clients.add(ws)
    try:
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        async with lock:
            clients.discard(ws)
    except Exception:
        async with lock:
            clients.discard(ws)


# =========================
# Debug telemetry
# =========================
LATEST_JPEG: bytes = b""
JPEG_LOCK = threading.Lock()

LAST_EMO: dict = {}
EMO_LOCK = threading.Lock()

LAST_STATE: dict = {}
STATE_LOCK = threading.Lock()


def _debug_hook(jpeg_bytes: bytes, meta: dict) -> None:
    global LATEST_JPEG
    with JPEG_LOCK:
        LATEST_JPEG = jpeg_bytes
    with EMO_LOCK:
        LAST_EMO.clear()
        LAST_EMO.update(meta)


def get_current_emotion_context() -> str:
    """Compact emotion context string for LLM prompting."""
    with EMO_LOCK:
        emo = dict(LAST_EMO)

    if not emo:
        return "unknown"

    label = (
        emo.get("label")
        or emo.get("emotion")
        or emo.get("top1")
        or emo.get("pred")
        or "unknown"
    )
    conf = emo.get("confidence") or emo.get("conf") or emo.get("score")
    top2 = emo.get("top2")
    bbox = emo.get("bbox") or emo.get("face_bbox")

    parts: list[str] = [f"label={label}"]
    if conf is not None:
        try:
            parts.append(f"conf={float(conf):.2f}")
        except Exception:
            parts.append(f"conf={conf}")
    if top2 is not None:
        parts.append(f"top2={top2}")
    if bbox is not None:
        parts.append(f"bbox={bbox}")
    return ", ".join(parts)


@app.get("/debug/status")
async def debug_status():
    with EMO_LOCK:
        emo = dict(LAST_EMO)
    with STATE_LOCK:
        st = dict(LAST_STATE)
    return JSONResponse({"emotion": emo, "state": st})


@app.get("/debug/mjpeg")
async def debug_mjpeg():
    async def gen():
        while True:
            with JPEG_LOCK:
                frame = LATEST_JPEG
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            await asyncio.sleep(0.05)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# =========================
# Event ids + memory
# =========================
_event_id = 0
_event_id_lock = threading.Lock()

EVENT_MEMORY: List[str] = []
EVENT_MEMORY_MAX = 12
MEM_LOCK = threading.Lock()


def next_event_id() -> int:
    global _event_id
    with _event_id_lock:
        _event_id += 1
        return _event_id


def current_event_id() -> int:
    with _event_id_lock:
        return _event_id


def remember(event: str) -> None:
    with MEM_LOCK:
        EVENT_MEMORY.append(event)
        if len(EVENT_MEMORY) > EVENT_MEMORY_MAX:
            EVENT_MEMORY.pop(0)


def get_memory() -> List[str]:
    with MEM_LOCK:
        return list(EVENT_MEMORY)


def make_packet(mode: str, subtitle: str, text: str, audio_url: str, event_id: int) -> Dict[str, Any]:
    return {
        "ts": "now",
        "event_id": event_id,
        "emotion": {"label": "neutral", "confidence": 0.5},
        "policy": {"tease_ok": True},
        "response": {"text": text, "style": "brain"},
        "screen": {"mode": mode, "subtitle": subtitle},
        "audio": {"url": audio_url},
    }


def schedule_reset(for_event_id: int, delay: float) -> None:
    def _do():
        if current_event_id() != for_event_id:
            return
        pkt = make_packet("neutral", "Ready.", "Locked in.", audio_url="", event_id=for_event_id)
        push_from_thread(pkt)

    t = threading.Timer(delay, _do)
    t.daemon = True
    t.start()


# =========================
# Globals: modules
# =========================
emotion_watcher: EmotionWatcher | None = None
tts: TTS | None = None
cosmos: CosmosVLLMClient | None = None
stt: WhisperSTT | None = None


# =========================
# TTS timeout wrapper (pyttsx3 inside TTS)
# =========================
def _tts_synth_with_timeout(tts_obj: TTS, text: str, prefix: str, timeout_s: float = 30.0) -> str | None:
    result: dict[str, str] = {}
    err: dict[str, Exception] = {}

    def worker():
        try:
            wav_name = tts_obj.synth_wav(text, prefix=prefix)
            result["wav"] = wav_name
        except Exception as e:
            err["e"] = e

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    th.join(timeout_s)

    if th.is_alive():
        print(f"[tts] pyttsx3 error: pyttsx3 timed out after {timeout_s}s")
        return None

    if "e" in err:
        print("[tts] error:", repr(err["e"]))
        return None

    return result.get("wav")


# =========================
# Cosmos JSON mode (for face/events) — no auto speaking
# =========================
SYSTEM_PROMPT_EVENTS = f"""You are DeskBot, a playful pixel robot head on a desk.
Return STRICT JSON only. No markdown. No extra keys.

Allowed mode values (must be exactly one of these):
{ALLOWED_MODES}

You must output JSON with exactly these keys:
- mode: one of the allowed mode values
- subtitle: short emoji or 1-3 words
- text: one short sentence (friendly, playful)

IMPORTANT:
- Look at what emotion William is displaying (provided as CURRENT_EMOTION) and cater your answer to that emotion.

Return example:
{{"mode":"happy","subtitle":"🙂","text":"Nice!"}}
"""


def _safe_fallback(event: str) -> CosmosReply:
    if event == "win":
        return CosmosReply("hype", "WIN", "Let’s goooo.")
    if event == "loss":
        return CosmosReply("angry", "LOSS", "Oof. Run it back.")
    if event.startswith("emotion:"):
        emo = event.split(":", 1)[1]
        if emo == "happiness":
            return CosmosReply("happy", "🙂", "Vibes are up.")
        if emo == "anger":
            return CosmosReply("angry", "😈", "I felt that one.")
        if emo == "sadness":
            return CosmosReply("sad", ":( ", "You good?")
        if emo == "surprise":
            return CosmosReply("surprised", "!!", "Yo—what happened?")
        return CosmosReply("neutral", "…", "Okay.")
    return CosmosReply("neutral", "…", f"Event: {event}")


def cosmos_reply_event(event: str, memory: List[str]) -> CosmosReply:
    if cosmos is None:
        return _safe_fallback(event)

    emo_ctx = get_current_emotion_context()

    user_prompt = f"""EVENT: {event}
RECENT_EVENTS: {memory}
CURRENT_EMOTION: {emo_ctx}

Return STRICT JSON only with keys: mode, subtitle, text."""

    try:
        reply = cosmos.generate_json(system=SYSTEM_PROMPT_EVENTS, user=user_prompt, temperature=0.7)
    except Exception as e:
        print("[cosmos] request error:", e)
        return _safe_fallback(event)

    mode = (reply.mode or "neutral").strip()
    subtitle = (reply.subtitle or "").strip()
    text = (reply.text or "").strip()

    if mode not in ALLOWED_MODES:
        mode = "neutral"
    if not text:
        text = "..."

    return CosmosReply(mode=mode, subtitle=subtitle, text=text)


# =========================
# Cosmos chat (for PTT text response) — improved relevance
# =========================

COSMOS_PTT_SYSTEM = """You are DeskBot, William’s sarcastic friend.
Rules:
- Respond ONLY to the user's last message. Be directly relevant.
- Use ONE sentence. No extra commentary, no lists.
- Light sarcasm is okay, but do not be cruel.
- If the user asks a question, answer it. If they greet you, greet back.
- If you are unsure what they meant, ask ONE short clarifying question.
"""

def cosmos_chat_reply(user_text: str) -> str:
    """
    Uses OpenAI-compatible vLLM endpoint:
    POST {COSMOS_BASE_URL}/v1/chat/completions
    """

    emo_ctx = get_current_emotion_context()

    url = f"{COSMOS_BASE_URL}/v1/chat/completions"
    payload = {
        "model": COSMOS_MODEL,
        "messages": [
            # Primary behavior: relevance + one sentence
            {"role": "system", "content": COSMOS_PTT_SYSTEM},

            # Secondary conditioning: emotion ONLY (don’t let it replace content)
            {"role": "system", "content": f"William's current emotion: {emo_ctx}. Gently match tone to this emotion, but stay on-topic."},

            # The actual transcript as the ONLY user message
            {"role": "user", "content": user_text},
        ],
        # Make it less creative, more grounded
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 60,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.2,
    }

    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    text = (data["choices"][0]["message"]["content"] or "").strip()

    # Safety clamp: enforce 1 sentence if it rambles
    if text.count(".") + text.count("!") + text.count("?") >= 2:
        # keep up to first sentence end
        for i, ch in enumerate(text):
            if ch in ".!?":
                text = text[: i + 1].strip()
                break

    return text


# =========================
# PTT toggle (start/stop)
# =========================
PTT_LOCK = threading.Lock()
PTT_ACTIVE = False
PTT_STREAM: sd.InputStream | None = None
PTT_FRAMES: List[np.ndarray] = []
PTT_SR = 48000


def _pick_input_defaults(device_index: int) -> int:
    info = sd.query_devices(device_index)
    sr = int(info.get("default_samplerate") or 48000)
    return sr


def _write_wav_mono16(path: Path, audio_f32: np.ndarray, samplerate: int) -> float:
    audio = np.clip(audio_f32, -1.0, 1.0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    pcm = (audio * 32767.0).astype(np.int16)

    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm.tobytes())
    return peak


def _ptt_start(eid: int) -> None:
    global PTT_ACTIVE, PTT_STREAM, PTT_FRAMES, PTT_SR

    if not PTT_LOCK.acquire(blocking=False):
        return
    try:
        if PTT_ACTIVE:
            return

        PTT_SR = _pick_input_defaults(VOICE_MIC_DEVICE)
        PTT_FRAMES = []

        def cb(indata, frames, time_info, status):
            mono = indata[:, 0].copy()
            PTT_FRAMES.append(mono)

        try:
            PTT_STREAM = sd.InputStream(
                samplerate=PTT_SR,
                channels=1,
                device=VOICE_MIC_DEVICE,
                callback=cb,
                dtype="float32",
                blocksize=0,
            )
            PTT_STREAM.start()
            PTT_ACTIVE = True
        except Exception as e:
            print("[ptt] start error:", e)
            PTT_ACTIVE = False
            PTT_STREAM = None
            push_from_thread(make_packet("worried", "Mic", f"Mic error: {e}", "", eid))
            schedule_reset(eid, 2.5)
            return

        push_from_thread(make_packet("thinking", "🎙️", "Listening… (press again to stop)", "", eid))
        with STATE_LOCK:
            LAST_STATE.clear()
            LAST_STATE.update({"ptt": "recording", "ts": time.time()})

    finally:
        PTT_LOCK.release()


def _ptt_stop_and_process(eid: int) -> None:
    global PTT_ACTIVE, PTT_STREAM, PTT_FRAMES

    if not PTT_LOCK.acquire(blocking=False):
        return
    try:
        if not PTT_ACTIVE:
            return

        try:
            assert PTT_STREAM is not None
            PTT_STREAM.stop()
            PTT_STREAM.close()
        except Exception:
            pass
        PTT_STREAM = None
        PTT_ACTIVE = False

        if not PTT_FRAMES:
            push_from_thread(make_packet("worried", "Mic", "No audio captured—try again.", "", eid))
            schedule_reset(eid, AUTO_RESET_DEFAULT)
            return

        audio = np.concatenate(PTT_FRAMES, axis=0)
        PTT_FRAMES = []

        peak = _write_wav_mono16(LAST_MIC_WAV, audio, PTT_SR)
        print(f"[ptt] saved mic wav: {LAST_MIC_WAV} sr={PTT_SR} peak={peak:.4f} len={audio.shape[0]}")

        if peak < MIN_PEAK:
            push_from_thread(make_packet("worried", "Mic", "Too quiet—try speaking closer.", "", eid))
            schedule_reset(eid, AUTO_RESET_DEFAULT)
            return

        push_from_thread(make_packet("thinking", "🧠", "Thinking…", "", eid))

        if stt is None:
            push_from_thread(make_packet("worried", "Err", "STT not loaded.", "", eid))
            schedule_reset(eid, 2.5)
            return

        print("[ptt] running STT…")
        user_text, _lang = stt.transcribe_wav(LAST_MIC_WAV)
        user_text = (user_text or "").strip()
        print(f"[ptt] STT text: {user_text!r}")

        if not user_text:
            push_from_thread(make_packet("worried", "…", "I didn’t catch that—try again?", "", eid))
            schedule_reset(eid, AUTO_RESET_DEFAULT)
            return

        # Cosmos generates reply text (NOT Ollama)
        try:
            print("[ptt] calling Cosmos chat…")
            reply_text = cosmos_chat_reply(user_text) or "…"
        except Exception as e:
            print("[ptt] cosmos chat error:", e)
            reply_text = "…"

        print(f"[ptt] Cosmos reply: {reply_text!r}")

        # TTS
        audio_url = ""
        if tts is not None and reply_text:
            print("[ptt] generating TTS wav…")
            wav_name = _tts_synth_with_timeout(tts, reply_text, prefix="ptt", timeout_s=30.0)
            if wav_name:
                wav_path = TTS_DIR / wav_name
                if wav_path.exists():
                    audio_url = f"/tts/{wav_name}"
                    print(f"[ptt] TTS file: {wav_path} exists=True")
                else:
                    print("[ptt] TTS missing after synth")
            else:
                print("[ptt] TTS timed out/failed")

        push_from_thread(make_packet("happy", "💬", reply_text, audio_url, eid))
        schedule_reset(eid, AUTO_RESET_DEFAULT)

        with STATE_LOCK:
            LAST_STATE.clear()
            LAST_STATE.update(
                {
                    "ptt": "done",
                    "heard": user_text,
                    "reply": reply_text,
                    "emotion_ctx": get_current_emotion_context(),
                    "peak": peak,
                    "sr": PTT_SR,
                    "ts": time.time(),
                }
            )

    finally:
        PTT_LOCK.release()


# =========================
# Button endpoint + hotkeys
# =========================
@app.post("/voice/ptt")
async def voice_ptt_toggle():
    emit_event("voice:toggle")
    return {"ok": True, "recording": not PTT_ACTIVE}


def emit_event(event: str) -> None:
    eid = next_event_id()
    remember(event)
    threading.Thread(target=_handle_event_sync, args=(event, eid), daemon=True).start()


def _handle_event_sync(event: str, eid: int) -> None:
    # PTT is the only path that speaks
    if event == "voice:toggle":
        if PTT_ACTIVE:
            _ptt_stop_and_process(eid)
        else:
            _ptt_start(eid)
        return

    # Non-PTT events: update face ONLY (no TTS)
    mem = get_memory()
    reply = cosmos_reply_event(event, mem)

    mode = reply.mode
    subtitle = reply.subtitle
    text = reply.text

    push_from_thread(make_packet(mode, subtitle, text, "", eid))

    delay = AUTO_RESET_SAD if event == "emotion:sadness" else AUTO_RESET_DEFAULT
    if event != "emotion:neutral":
        schedule_reset(eid, delay)


# =========================
# Startup/shutdown
# =========================
@app.on_event("startup")
async def _startup() -> None:
    global SERVER_LOOP, tts, cosmos, stt, emotion_watcher
    SERVER_LOOP = asyncio.get_running_loop()
    print("[server] captured event loop")

    tts = TTS(TTS_DIR)
    cosmos = CosmosVLLMClient(base_url=COSMOS_BASE_URL, model=COSMOS_MODEL, timeout_s=120)

    # STT: keep tiny for speed (change if needed)
    stt = WhisperSTT(STTConfig(model_size="tiny", device="cuda", compute_type="float16"))

    start_hotkeys(emit_event)
    print("[server] hotkeys started")

    if EMO_MODEL_PATH.exists():
        emotion_watcher = EmotionWatcher(
            emit_event=emit_event,
            model_path=EMO_MODEL_PATH,
            cfg=EmotionWatcherConfig(
                camera_index=0,
                backend="dshow",
                debug=False,
                debug_stream=True,
                debug_stream_every_n=2,
            ),
            prefer_gpu=True,
            debug_hook=_debug_hook,
        )
        emotion_watcher.start()
        print("[emotion] watcher started (YuNet)")
        print("[server] emotion watcher started")
    else:
        print(f"[server] emotion model not found at {EMO_MODEL_PATH} (ok to continue)")


@app.on_event("shutdown")
async def _shutdown() -> None:
    global emotion_watcher
    if emotion_watcher:
        emotion_watcher.stop()
        emotion_watcher = None


@app.get("/test_event/{event}")
async def test_event(event: str):
    emit_event(event)
    return {"ok": True, "event": event}