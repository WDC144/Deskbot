from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from pc_brain.audio_capture import record_wav, AudioConfig
from pc_brain.stt import WhisperSTT, STTConfig
from pc_brain.ollama_client import OllamaClient


class VoiceLoop:
    def __init__(
        self,
        tmp_dir: Path,
        mic_device: int = 35,
        capture_rate: int = 48000,
        ollama_model: str = "gemma3:4b",
    ):
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(exist_ok=True)

        self.mic_device = mic_device
        self.capture_rate = capture_rate

        self.stt = WhisperSTT(STTConfig(model_size="base", device="cuda", compute_type="float16"))
        self.ollama = OllamaClient(ollama_model)

    def run_once(self, seconds: float = 4.0) -> tuple[str, str]:
        wav_16k = self.tmp_dir / "ptt_16k.wav"
        peak = record_wav(wav_16k, seconds, AudioConfig(device=self.mic_device, capture_rate=self.capture_rate))
        if peak < 0.002:
            return "", ""

        text, _lang = self.stt.transcribe_wav(wav_16k)
        if not text:
            return "", ""

        system = "You are DeskBot, a tiny desk robot. Reply in ONE short sentence. Playful but friendly."
        reply = self.ollama.chat(system=system, user=text)
        return text, reply