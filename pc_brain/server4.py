from __future__ import annotations

import asyncio
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import sounddevice as sd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pc_brain.hotkeys import start_hotkeys
from pc_brain.tts import TTS
from pc_brain.emotion_watcher import EmotionWatcher, EmotionWatcherConfig
from pc_brain.cosmos_client import CosmosVLLMClient, CosmosReply

from pc_brain.stt import WhisperSTT, STTConfig
from pc_brain.ollama_client import OllamaClient

# =========================
# Paths / config
# =========================
APP_DIR = Path(__file__).resolve().parent
UI_DIR = APP_DIR / "ui"
TTS_DIR = APP_DIR / "tts_out"
TTS_DIR.mkdir(exist_ok=True)

EMO_MODEL_PATH = APP_DIR / "models" / "emotion-ferplus-8.onnx"

# Cosmos (optional for non-voice events)
COSMOS_BASE_URL = "http://localhost:8001"
COSMOS_MODEL = "nvidia/Cosmos-Reason2-2B"

# Voice
VOICE_MIC_DEVICE = 35  # your Yeti WASAPI index
OLLAMA_MODEL = "gemma3:4b"

# ---- STEP 1: New always-on "sarcastic friend" base prompt ----
OLLAMA_SYSTEM_BASE = (
    "You are DeskBot. Speak like William's sarcastic friend.\n"
    "- Tone: witty, teasing, playful, slightly roast-y, but NOT mean.\n"
    "- Keep it friendly and supportive underneath the sarcasm.\n"
    "- No profanity unless the user uses it first.\n"
    "- Do not use slurs or hateful/harassing language.\n"
    "- Reply with ONE short sentence (max ~18 words).\n"
    "- Be playful and sarcastic, but NOT mean, cruel, or insulting."
    "- No pet names (no “darling”, “sweetie”, etc)."
    "- Always respond directly to what William just said."
    "- If William greets you, greet back + a light sarcastic quip."
    "- If William asks a question, answer it."
)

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


# ---- STEP 2: Emotion context helper for Ollama ----
def get_emotion_context_for_llm() -> str:
    """
    Returns a compact snippet like:
      'Observed emotion: happiness (0.82). Top2: happiness=0.82, neutral=0.12.'
    Works even if watcher uses slightly different meta keys.
    """
    with EMO_LOCK:
        e = dict(LAST_EMO)

    label = (e.get("label") or e.get("cand") or e.get("emotion") or "unknown")
    conf = e.get("confidence") or e.get("conf")
    top2 = e.get("top2")

    has_face = e.get("has_face")
    if has_face is None:
        has_face = bool(e.get("bbox"))

    if label == "NO_FACE" or has_face is False:
        return "Observed emotion: unknown (no face detected)."

    conf_s = "?"
    if isinstance(conf, (int, float)):
        conf_s = f"{float(conf):.2f}"

    top2_s = ""
    if isinstance(top2, dict):
        items = sorted(top2.items(), key=lambda kv: kv[1], reverse=True)[:2]
        parts = []
        for k, v in items:
            if isinstance(v, (int, float)):
                parts.append(f"{k}={v:.2f}")
            else:
                parts.append(f"{k}=?")
        top2_s = " Top2: " + ", ".join(parts)

    return f"Observed emotion: {label} ({conf_s}).{top2_s}"


def _get_latest_emo_label_conf() -> Tuple[str, float]:
    """
    Pull latest label/conf from LAST_EMO, used for choosing face mode.
    """
    with EMO_LOCK:
        e = dict(LAST_EMO)
    label = (e.get("label") or e.get("cand") or e.get("emotion") or "unknown")
    conf = e.get("confidence") or e.get("conf") or 0.0
    try:
        conf_f = float(conf)
    except Exception:
        conf_f = 0.0
    return str(label), conf_f


def _mode_for_emotion(label: str, conf: float) -> Tuple[str, str]:
    """
    Map emotion labels -> UI modes you actually have assets for.
    Key change: happiness can become laughing when strong.
    """
    l = (label or "").lower().strip()

    # common aliases
    if l in ("happy", "happiness", "smile", "smiling"):
        # stronger happiness -> laughing
        return ("laughing", "😂") if conf >= 0.85 else ("happy", "🙂")

    if l in ("surprise", "surprised"):
        return ("surprised", "😲")

    if l in ("anger", "angry", "mad"):
        return ("angry", "😈")

    if l in ("sad", "sadness"):
        return ("sad", "☹️")

    if l in ("neutral",):
        return ("neutral", "•")

    # fallback
    return ("neutral", "•")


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
ollama: OllamaClient | None = None


# =========================
# TTS timeout wrapper
# =========================
def _tts_synth_with_timeout(tts_obj: TTS, text: str, prefix: str, timeout_s: float = 20.0) -> str | None:
    """
    Runs tts_obj.synth_wav in a worker thread. Returns wav filename on success,
    or None on timeout/error.
    """
    result: dict[str, str] = {}
    err: dict[str, Exception] = {}

    def worker():
        try:
            wav_name = tts_obj.synth_wav(text, prefix=prefix, timeout_s=timeout_s)
            result["wav"] = wav_name
        except Exception as e:
            err["e"] = e

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    th.join(timeout_s + 1.0)

    if th.is_alive():
        print(f"[tts] timeout after {timeout_s}s (skipping wav)")
        return None

    if "e" in err:
        print("[tts] error:", repr(err["e"]))
        return None

    return result.get("wav")


# =========================
# Cosmos helpers (unchanged here)
# =========================
SYSTEM_PROMPT = f"""You are DeskBot, a playful pixel robot head on a desk.
Return STRICT JSON only. No markdown. No extra keys.

Allowed mode values (must be exactly one of these):
{ALLOWED_MODES}

You must output JSON with exactly these keys:
- mode: one of the allowed mode values
- subtitle: short emoji or 1-3 words
- text: one short sentence to speak (friendly, playful)

Behavior:
- win: hype / excited
- loss: teasing but encouraging
- emotion:anger -> angry (gentle tease)
- emotion:happiness -> happy or laughing
- emotion:sadness -> sad (supportive)
- emotion:surprise -> surprised
- emotion:neutral -> neutral (short)
- If uncertain, use neutral.

Return example:
{{"mode":"happy","subtitle":"🙂","text":"Nice! That was clean."}}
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
            return CosmosReply("sad", ":( ", "You good? We bounce back.")
        if emo == "surprise":
            return CosmosReply("surprised", "!!", "Yo—what happened?")
        return CosmosReply("neutral", "…", "Okay.")
    return CosmosReply("neutral", "…", f"Event: {event}")


def cosmos_reply(event: str, memory: List[str]) -> CosmosReply:
    if cosmos is None:
        return _safe_fallback(event)

    user_prompt = f"""EVENT: {event}
RECENT_EVENTS: {memory}

Return STRICT JSON only with keys: mode, subtitle, text."""

    try:
        reply = cosmos.generate_json(system=SYSTEM_PROMPT, user=user_prompt, temperature=0.7)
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


def _play_wav_blocking(path: Path, output_device: int | None = None) -> None:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        n = wf.getnframes()
        pcm = wf.readframes(n)
    data_i16 = np.frombuffer(pcm, dtype=np.int16)
    if ch > 1:
        data_i16 = data_i16.reshape(-1, ch).mean(axis=1).astype(np.int16)
    data = (data_i16.astype(np.float32) / 32768.0)

    sd.play(data, sr, device=output_device)
    sd.wait()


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

        if ollama is None:
            push_from_thread(make_packet("worried", "Err", "Ollama not loaded.", "", eid))
            schedule_reset(eid, 2.5)
            return

        # ---- STEP 3: Inject emotion context into Ollama prompt ----
        emo_ctx = get_emotion_context_for_llm()
        system_prompt = (
            OLLAMA_SYSTEM_BASE
            + "\nContext from camera:\n"
            + emo_ctx
            + "\nUse the emotion context to adjust your sarcasm level:\n"
            + "- anger/sadness -> gentler, supportive\n"
            + "- happiness -> more playful teasing\n"
            + "- surprise -> curious/witty\n"
            + "- neutral/unknown -> normal sarcastic friend\n"
        )
        user_prompt = (
            f"User just said: {user_text}\n"
            "Respond as my sarcastic friend."
        )

        print("[ptt] calling Ollama…")
        reply_text = (ollama.chat(system_prompt, user_prompt) or "").strip() or "…"
        print(f"[ptt] Ollama reply: {reply_text!r}")

        # ---- Choose face mode for the reply based on what you're showing ----
        emo_label, emo_conf = _get_latest_emo_label_conf()
        face_mode, face_sub = _mode_for_emotion(emo_label, emo_conf)
        # If face_mode isn't in your allowed modes for some reason, clamp:
        if face_mode not in ALLOWED_MODES:
            face_mode, face_sub = "happy", "💬"

        # ---- TTS ----
        audio_url = ""
        wav_path: Path | None = None
        if tts is not None and reply_text:
            print("[ptt] generating TTS wav…")
            wav_name = _tts_synth_with_timeout(tts, reply_text, prefix="ollama", timeout_s=20.0)
            if wav_name:
                wav_path = TTS_DIR / wav_name
                print(f"[ptt] TTS file: {wav_path} exists={wav_path.exists()}")
                if wav_path.exists():
                    audio_url = f"/tts/{wav_name}"
            else:
                print("[ptt] TTS skipped (timeout/error)")

        # UI update first (NOW uses laughing/surprised when appropriate)
        push_from_thread(make_packet(face_mode, face_sub, reply_text, audio_url, eid))
        schedule_reset(eid, AUTO_RESET_DEFAULT)

        # Play through speakers without blocking pipeline
        if wav_path and wav_path.exists():

            def _play():
                try:
                    _play_wav_blocking(wav_path, output_device=None)
                except Exception as e:
                    print("[audio] playback error:", e)

            threading.Thread(target=_play, daemon=True).start()

        with STATE_LOCK:
            LAST_STATE.clear()
            LAST_STATE.update(
                {
                    "ptt": "done",
                    "heard": user_text,
                    "reply": reply_text,
                    "peak": peak,
                    "sr": PTT_SR,
                    "emo_ctx": emo_ctx,
                    "emo_label": emo_label,
                    "emo_conf": emo_conf,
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
    """
    Toggle PTT and return immediate UI state so the button can update.
    """
    emit_event("voice:toggle")
    return {"ok": True, "recording": (not PTT_ACTIVE)}


def emit_event(event: str) -> None:
    eid = next_event_id()
    remember(event)
    threading.Thread(target=_handle_event_sync, args=(event, eid), daemon=True).start()


def _handle_event_sync(event: str, eid: int) -> None:
    # --- PTT toggle path ---
    if event == "voice:toggle":
        if PTT_ACTIVE:
            _ptt_stop_and_process(eid)
        else:
            _ptt_start(eid)
        return

    # --- NEW: emotion watcher events directly drive face modes (including laughing/surprised) ---
    if event.startswith("emotion:"):
        # event format: emotion:happiness / emotion:surprise / etc
        emo = event.split(":", 1)[1].strip()
        # Use latest confidence to decide laughing vs happy, etc.
        latest_label, latest_conf = _get_latest_emo_label_conf()
        # Prefer the event's label, but use latest conf
        mode, sub = _mode_for_emotion(emo, latest_conf)

        # Update face only; no speech (keep it simple/reliable)
        push_from_thread(make_packet(mode, sub, "", "", eid))

        delay = AUTO_RESET_SAD if emo in ("sad", "sadness") else AUTO_RESET_DEFAULT
        schedule_reset(eid, delay)

        with STATE_LOCK:
            LAST_STATE.clear()
            LAST_STATE.update(
                {
                    "event": event,
                    "mode": mode,
                    "subtitle": sub,
                    "emo_label": latest_label,
                    "emo_conf": latest_conf,
                    "ts": time.time(),
                }
            )
        return

    # --- everything else uses Cosmos ---
    mem = get_memory()
    reply = cosmos_reply(event, mem)

    mode = reply.mode
    subtitle = reply.subtitle
    text = reply.text

    push_from_thread(make_packet(mode, subtitle, text, "", eid))

    delay = AUTO_RESET_SAD if event == "emotion:sadness" else AUTO_RESET_DEFAULT
    if event != "emotion:neutral":
        schedule_reset(eid, delay)

    # optional Cosmos TTS (leave as-is)
    # audio_url = ""
    # if tts is not None and text:
    #     wav_name = _tts_synth_with_timeout(tts, text, prefix="cosmos", timeout_s=20.0)
    #     if wav_name:
    #         audio_url = f"/tts/{wav_name}"
    #
    # if audio_url and current_event_id() == eid:
    #     push_from_thread(make_packet(mode, subtitle, text, audio_url, eid))


# =========================
# Startup/shutdown
# =========================
@app.on_event("startup")
async def _startup() -> None:
    global SERVER_LOOP, tts, cosmos, stt, ollama, emotion_watcher
    SERVER_LOOP = asyncio.get_running_loop()
    print("[server] captured event loop")

    tts = TTS(TTS_DIR)
    cosmos = CosmosVLLMClient(base_url=COSMOS_BASE_URL, model=COSMOS_MODEL, timeout_s=120)

    # keep your current STT settings here; change model_size if you want
    stt = WhisperSTT(STTConfig(model_size="tiny", device="cuda", compute_type="float16"))

    ollama = OllamaClient(OLLAMA_MODEL)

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