from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


def _sanitize(text: str) -> str:
    # SAPI/pyttsx3 can choke on emojis + some unicode punctuation
    repl = {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "…": "...",
    }
    for a, b in repl.items():
        text = text.replace(a, b)
    # strip emojis / non-ascii
    text = text.encode("ascii", "ignore").decode("ascii")
    return text.strip()


class TTS:
    """
    Robust Windows TTS:
    - Uses pyttsx3 but runs it in a separate subprocess per request.
    - If SAPI hangs, subprocess times out and we keep going.
    """

    def __init__(self, out_dir: Path, rate: int = 190, volume: float = 1.0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(exist_ok=True)
        self.rate = int(rate)
        self.volume = float(volume)

    def close(self) -> None:
        # nothing persistent to close
        return

    def synth_wav(self, text: str, prefix: str = "tts", timeout_s: float = 20.0) -> str:
        clean = _sanitize(text)
        if not clean:
            clean = "..."

        out_name = f"{prefix}_{int(time.time())}.wav"
        out_path = self.out_dir / out_name

        # Pass text via stdin to avoid quoting issues
        py = r"""
import sys
from pathlib import Path
import pyttsx3

out_path = Path(sys.argv[1])
rate = int(sys.argv[2])
volume = float(sys.argv[3])

text = sys.stdin.read()

engine = pyttsx3.init()   # Windows SAPI5
engine.setProperty("rate", rate)
engine.setProperty("volume", volume)

out_path.parent.mkdir(exist_ok=True)
engine.save_to_file(text, str(out_path))
engine.runAndWait()
engine.stop()
print(str(out_path))
"""
        try:
            cp = subprocess.run(
                [sys.executable, "-c", py, str(out_path), str(self.rate), str(self.volume)],
                input=clean,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"pyttsx3 subprocess timed out after {timeout_s}s")

        if cp.returncode != 0:
            raise RuntimeError(f"pyttsx3 subprocess failed: {cp.stderr.strip() or cp.stdout.strip()}")

        # Validate file
        if not out_path.exists() or out_path.stat().st_size < 1000:
            raise RuntimeError("pyttsx3 wrote no wav (file missing/too small)")

        return out_name