from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Any, Optional

import cv2
import numpy as np
from pynput import keyboard

from .tts import TTS


@dataclass
class BrainConfig:
    camera_index: int = 0
    # Trigger thresholds
    smile_trigger_frames: int = 3         # how many consecutive frames count as "smile"
    smile_cooldown_sec: float = 8.0       # don't retrigger smile too often
    hotkey_cooldown_sec: float = 2.0
    # Webcam processing
    target_fps: float = 12.0
    frame_width: int = 640               # lower for speed
    frame_height: int = 360


class DeskBotBrain:
    """
    Runs in a background thread:
    - reads webcam
    - detects smiles (OpenCV cascade)
    - listens for hotkeys W/L
    - generates TTS wav
    - emits reaction packets through a callback (broadcast)
    """
    def __init__(
        self,
        ui_state_getter: Callable[[], Dict[str, Any]],
        emit_packet: Callable[[Dict[str, Any]], None],
        tts_out_dir: Path,
        cfg: Optional[BrainConfig] = None,
    ):
        self.cfg = cfg or BrainConfig()
        self.emit_packet = emit_packet
        self.ui_state_getter = ui_state_getter

        self.tts = TTS(tts_out_dir)

        self._stop = threading.Event()
        self._last_smile_ts = 0.0
        self._last_hotkey_ts = 0.0

        self._smile_run = 0
        self._kb_listener = None

        # OpenCV cascades (built-in paths)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        # Smile cascade is crude but works well enough for a demo
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml"
        )

    def start(self):
        # Start hotkeys
        self._kb_listener = keyboard.Listener(on_press=self._on_key_press)
        self._kb_listener.start()

        # Start webcam thread
        t = threading.Thread(target=self._run_webcam_loop, daemon=True)
        t.start()

    def stop(self):
        self._stop.set()
        if self._kb_listener:
            self._kb_listener.stop()

    # ----------------------------
    # Hotkey handling
    # ----------------------------
    def _on_key_press(self, key):
        try:
            ch = key.char.lower()
        except Exception:
            return

        now = time.time()
        if now - self._last_hotkey_ts < self.cfg.hotkey_cooldown_sec:
            return

        if ch == "w":
            self._last_hotkey_ts = now
            self._react(event="win", emotion="happy", mode="sparkle_smile")
        elif ch == "l":
            self._last_hotkey_ts = now
            self._react(event="loss", emotion="frustrated", mode="concerned")

    # ----------------------------
    # Webcam loop + smile trigger
    # ----------------------------
    def _run_webcam_loop(self):
        cap = cv2.VideoCapture(self.cfg.camera_index)
        # Set a smaller resolution for speed
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)

        if not cap.isOpened():
            print("[Brain] ERROR: could not open webcam.")
            return

        dt = 1.0 / max(self.cfg.target_fps, 1.0)

        while not self._stop.is_set():
            t0 = time.time()

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            # grayscale for cascades
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # detect face(s)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            smiling = False
            for (x, y, w, h) in faces[:1]:  # only the largest/first face for stability
                roi_gray = gray[y:y+h, x:x+w]

                # Smile detection: scaleFactor/minNeighbors tuned for fewer false positives
                smiles = self.smile_cascade.detectMultiScale(
                    roi_gray, scaleFactor=1.7, minNeighbors=20, minSize=(25, 25)
                )
                if len(smiles) > 0:
                    smiling = True
                break

            # debounced smile trigger
            if smiling:
                self._smile_run += 1
            else:
                self._smile_run = 0

            now = time.time()
            if (
                self._smile_run >= self.cfg.smile_trigger_frames
                and (now - self._last_smile_ts) > self.cfg.smile_cooldown_sec
            ):
                self._last_smile_ts = now
                self._smile_run = 0
                self._react(event="smile", emotion="happy", mode="sparkle_smile")

            # keep loop timing
            elapsed = time.time() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

        cap.release()

    # ----------------------------
    # Reaction packet + TTS
    # ----------------------------
    def _react(self, event: str, emotion: str, mode: str):
        """
        Generate a line + wav, then emit packet to Pi UI.
        """
        ui_state = self.ui_state_getter()
        muted = bool(ui_state.get("muted", False))
        vibe = ui_state.get("vibe", "chill")  # "hype" or "chill"

        text = self._make_line(event=event, emotion=emotion, vibe=vibe)

        audio_url = ""
        if not muted:
            wav_name = self.tts.synth_wav(text, prefix=event)
            audio_url = f"/tts/{wav_name}"

        pkt = {
            "ts": "now",
            "emotion": {"label": emotion, "confidence": 0.8},
            "policy": {"tease_ok": (emotion != "frustrated")},
            "response": {"text": text, "style": f"{event}_{vibe}"},
            "screen": {"mode": mode, "subtitle": text},
            "audio": {"url": audio_url},
        }

        self.emit_packet(pkt)

    def _make_line(self, event: str, emotion: str, vibe: str) -> str:
        """
        Rule-based one-liners (we will swap this to Cosmos Reason 2 later).
        """
        if event == "win" or event == "smile":
            if vibe == "hype":
                return "LET’S GO!! That was clean. Absolute gamer moment."
            return "Nice! You made that look easy—GG!"
        if event == "loss":
            # keep it gentle
            if vibe == "hype":
                return "Oof. That one hurt. Run it back—no fear."
            return "Brutal. Take a breath—next round is yours."
        return "I’m watching. Something’s happening."
