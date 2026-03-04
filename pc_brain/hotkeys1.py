from __future__ import annotations

import threading
import time
from typing import Callable, Dict, Any


def _packet(mode: str, subtitle: str, text: str) -> Dict[str, Any]:
    return {
        "ts": "now",
        "emotion": {"label": "neutral", "confidence": 0.5},
        "policy": {"tease_ok": True},
        "response": {"text": text, "style": "hotkey"},
        "screen": {"mode": mode, "subtitle": subtitle},
        "audio": {"url": ""},
    }


def start_hotkeys(push: Callable[[Dict[str, Any]], None]) -> None:
    """
    Global hotkeys:
      F9  -> WIN (hype)
      F10 -> LOSS (angry)
      F8  -> RESET (neutral)

    push(pkt) MUST be a normal thread-safe function (non-async).
    server.py provides push_from_thread().
    """
    import keyboard  # pip install keyboard

    def on_win():
        push(_packet("hype", "WIN 🏆", "Huge W. That was clean 😄"))

    def on_loss():
        push(_packet("angry", "LOSS 😈", "Oof. Skill issue? 😏 (kidding… mostly)"))

    def on_reset():
        push(_packet("neutral", "Ready.", "Locked in."))

    def runner():
        keyboard.add_hotkey("F9", on_win, suppress=False)
        keyboard.add_hotkey("F10", on_loss, suppress=False)
        keyboard.add_hotkey("F8", on_reset, suppress=False)
        print("[hotkeys] Registered: F9=WIN, F10=LOSS, F8=RESET")
        while True:
            time.sleep(1)

    threading.Thread(target=runner, daemon=True).start()