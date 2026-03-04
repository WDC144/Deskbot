from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from faster_whisper import WhisperModel


@dataclass
class STTConfig:
    model_size: str = "base"       # good start: "base" or "small"
    device: str = "cuda"           # use "cpu" if needed
    compute_type: str = "float16"  # for cuda; if cpu use "int8"


class WhisperSTT:
    def __init__(self, cfg: STTConfig):
        self.cfg = cfg
        self.model = WhisperModel(
            cfg.model_size,
            device=cfg.device,
            compute_type=cfg.compute_type,
        )

    def transcribe_wav(self, wav_path: Path) -> Tuple[str, str]:
        """
        Returns (text, language)
        """
        segments, info = self.model.transcribe(
            str(wav_path),
            beam_size=5,
            vad_filter=True,          # helps ignore silence
            vad_parameters=dict(min_silence_duration_ms=300),
        )
        text = " ".join([s.text.strip() for s in segments if s.text]).strip()
        lang = getattr(info, "language", "unknown")
        return text, lang