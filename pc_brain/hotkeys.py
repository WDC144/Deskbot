from __future__ import annotations

import threading
import time
from typing import Callable


def start_hotkeys(emit_event: Callable[[str], None]) -> None:
    """
    Global hotkeys:
      F9  -> WIN
      F10 -> LOSS
      F8  -> RESET
      F7  -> PTT toggle (start/stop mic recording)
    """
    import keyboard

    def runner():
        keyboard.add_hotkey("F9", lambda: emit_event("win"), suppress=False)
        keyboard.add_hotkey("F10", lambda: emit_event("loss"), suppress=False)
        keyboard.add_hotkey("F8", lambda: emit_event("reset"), suppress=False)

        # NEW
        keyboard.add_hotkey("F7", lambda: emit_event("voice:toggle"), suppress=False)

        print("[hotkeys] Registered: F9=WIN, F10=LOSS, F8=RESET, F7=PTT_TOGGLE")
        while True:
            time.sleep(1)

    threading.Thread(target=runner, daemon=True).start()