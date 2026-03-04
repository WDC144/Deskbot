from __future__ import annotations

import time
import uuid
from pathlib import Path

import pyttsx3


class TTS:
    """
    Local Windows TTS that saves to WAV using SAPI via pyttsx3.
    """
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.engine = pyttsx3.init()  # Windows SAPI5

        # Optional: tweak rate/volume/voice
        # self.engine.setProperty("rate", 175)
        # self.engine.setProperty("volume", 1.0)

    def synth_wav(self, text: str, prefix: str = "clip") -> str:
        """
        Saves a wav file into out_dir and returns filename (not full path).
        """
        fname = f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        fpath = self.out_dir / fname

        # pyttsx3 writes async; runAndWait blocks until done
        self.engine.save_to_file(text, str(fpath))
        self.engine.runAndWait()

        return fname
