from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    device: int | None = None  # input device index


def record_wav(out_path: Path, seconds: float, cfg: AudioConfig = AudioConfig()) -> float:
    """
    Records audio and returns peak absolute amplitude (0..1).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    audio = sd.rec(
        int(seconds * cfg.sample_rate),
        samplerate=cfg.sample_rate,
        channels=cfg.channels,
        dtype="float32",
        device=cfg.device,
    )
    sd.wait()

    # audio shape: (N, channels)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0

    sf.write(str(out_path), audio, cfg.sample_rate)
    return peak