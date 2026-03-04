from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf


@dataclass
class PTTConfig:
    device: int = 35
    capture_rate: int = 48000
    channels: int = 1
    stt_rate: int = 16000


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x.astype(np.float32, copy=False)
    n_src = x.shape[0]
    n_dst = int(round(n_src * (dst_sr / src_sr)))
    if n_dst <= 1:
        return x[:1].astype(np.float32, copy=False)
    src_idx = np.linspace(0, n_src - 1, num=n_src, dtype=np.float64)
    dst_idx = np.linspace(0, n_src - 1, num=n_dst, dtype=np.float64)
    y = np.interp(dst_idx, src_idx, x.astype(np.float64)).astype(np.float32)
    return y


class PTTRecorder:
    def __init__(self, cfg: PTTConfig, out_dir: Path):
        self.cfg = cfg
        self.out_dir = out_dir
        self.out_dir.mkdir(exist_ok=True)

        self._lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._chunks: list[np.ndarray] = []
        self._recording = False

    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def start(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._chunks = []
            self._recording = True

        def callback(indata, frames, time_info, status):
            if status:
                # status messages are normal sometimes
                pass
            with self._lock:
                if not self._recording:
                    return
                # copy to avoid referencing internal buffer
                self._chunks.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=self.cfg.capture_rate,
            channels=self.cfg.channels,
            dtype="float32",
            device=self.cfg.device,
            callback=callback,
        )
        self._stream.start()

    def stop_and_save_16k(self, basename: str = "ptt") -> tuple[Path, float]:
        """
        Stops recording and writes:
          <basename>_raw.wav (capture_rate)
          <basename>_16k.wav (stt_rate)
        Returns: (path_to_16k_wav, peak_16k)
        """
        with self._lock:
            if not self._recording:
                # return last file path maybe; but keep simple
                raise RuntimeError("Not recording")
            self._recording = False

        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        finally:
            self._stream = None

        with self._lock:
            chunks = self._chunks
            self._chunks = []

        if not chunks:
            wav16 = self.out_dir / f"{basename}_16k.wav"
            sf.write(str(wav16), np.zeros((1,), dtype=np.float32), self.cfg.stt_rate)
            return wav16, 0.0

        audio = np.concatenate(chunks, axis=0)  # shape (N, ch)
        if audio.ndim == 2 and audio.shape[1] > 1:
            audio_mono = np.mean(audio, axis=1).astype(np.float32)
        else:
            audio_mono = audio.reshape(-1).astype(np.float32)

        raw_path = self.out_dir / f"{basename}_raw.wav"
        sf.write(str(raw_path), audio_mono, self.cfg.capture_rate)

        audio_16k = _resample_linear(audio_mono, self.cfg.capture_rate, self.cfg.stt_rate)
        peak = float(np.max(np.abs(audio_16k))) if audio_16k.size else 0.0

        wav16 = self.out_dir / f"{basename}_16k.wav"
        sf.write(str(wav16), audio_16k, self.cfg.stt_rate)
        return wav16, peak