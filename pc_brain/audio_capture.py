from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


@dataclass
class AudioConfig:
    device: int | None = None      # input device index
    capture_rate: int = 48000      # Yeti usually supports 48k
    channels: int = 1
    stt_rate: int = 16000          # what we want for Whisper


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Simple linear resampler (good enough for speech)."""
    if src_sr == dst_sr:
        return x
    n_src = x.shape[0]
    n_dst = int(round(n_src * (dst_sr / src_sr)))
    if n_dst <= 1:
        return x[:1]
    src_idx = np.linspace(0, n_src - 1, num=n_src, dtype=np.float64)
    dst_idx = np.linspace(0, n_src - 1, num=n_dst, dtype=np.float64)
    y = np.interp(dst_idx, src_idx, x.astype(np.float64)).astype(np.float32)
    return y


def record_wav(out_path_16k: Path, seconds: float, cfg: AudioConfig = AudioConfig()) -> float:
    """
    Records from mic at capture_rate, then resamples to 16k mono and saves to out_path_16k.
    Also saves the raw capture wav beside it as *_raw.wav.
    Returns peak amplitude of the 16k signal (0..1).
    """
    out_path_16k.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path_16k.with_name(out_path_16k.stem + "_raw.wav")

    # Record at capture_rate
    audio = sd.rec(
        int(seconds * cfg.capture_rate),
        samplerate=cfg.capture_rate,
        channels=cfg.channels,
        dtype="float32",
        device=cfg.device,
    )
    sd.wait()

    # If stereo sneaks in, downmix
    if audio.ndim == 2 and audio.shape[1] > 1:
        audio_mono = np.mean(audio, axis=1).astype(np.float32)
    else:
        audio_mono = audio.reshape(-1).astype(np.float32)

    # Save raw
    sf.write(str(raw_path), audio_mono, cfg.capture_rate)

    # Resample to 16k
    audio_16k = _resample_linear(audio_mono, cfg.capture_rate, cfg.stt_rate)

    peak = float(np.max(np.abs(audio_16k))) if audio_16k.size else 0.0
    sf.write(str(out_path_16k), audio_16k, cfg.stt_rate)
    return peak