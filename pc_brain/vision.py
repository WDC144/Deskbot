from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import cv2


@dataclass
class VisionConfig:
    camera_index: int = 0
    fps: float = 12.0
    frame_width: int = 640
    frame_height: int = 360

    # --- Trigger tuning ---
    smile_on_frames: int = 2          # smiling must be detected this many frames in a row to count as "stable smile"
    not_smile_off_frames: int = 4     # must be NOT-smiling this many frames in a row to re-arm
    smile_cooldown_sec: float = 1.0   # minimum seconds between triggers

    # --- Detection parameters ---
    face_scale_factor: float = 1.2
    face_min_neighbors: int = 5
    face_min_size: tuple[int, int] = (90, 90)

    smile_scale_factor: float = 1.7
    smile_min_neighbors: int = 20
    smile_min_size: tuple[int, int] = (25, 25)

    # --- Robustness ---
    backend: str = "dshow"            # best for Windows; try "msmf" if needed
    reopen_after_failures: int = 30
    reopen_sleep_sec: float = 0.5

    debug: bool = True               # turn on prints


class VisionSmileTrigger:
    """
    Reliable re-triggering logic:
      - Build a "stable smile" state using smile_on_frames
      - Fire only on the RISING EDGE of stable smile
      - Re-arm only after stable NOT-smile for not_smile_off_frames
      - Cooldown limits spam
    """

    def __init__(
        self,
        emit_event: Callable[[str], None],
        cfg: Optional[VisionConfig] = None,
    ):
        self.cfg = cfg or VisionConfig()
        self.emit_event = emit_event

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._fail_run = 0

        # frame counters
        self._smile_run = 0
        self._not_smile_run = 0

        # state + cooldown
        self._stable_smile = False
        self._armed = True
        self._last_trigger_ts = 0.0

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml"
        )

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[vision] smile trigger started")

    def stop(self) -> None:
        self._stop.set()

    def _open_camera(self) -> cv2.VideoCapture:
        if self.cfg.backend.lower() == "dshow":
            cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW)
        elif self.cfg.backend.lower() == "msmf":
            cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_MSMF)
        else:
            cap = cv2.VideoCapture(self.cfg.camera_index)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _loop(self) -> None:
        cap = self._open_camera()
        if not cap.isOpened():
            print("[vision] ERROR: could not open webcam. Try camera_index=1 or backend='msmf'.")
            return

        dt = 1.0 / max(1.0, self.cfg.fps)

        while not self._stop.is_set():
            t0 = time.time()

            ok, frame = cap.read()
            if not ok or frame is None:
                self._fail_run += 1
                if self._fail_run >= self.cfg.reopen_after_failures:
                    print("[vision] too many camera read failures — reopening camera...")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    time.sleep(self.cfg.reopen_sleep_sec)
                    cap = self._open_camera()
                    self._fail_run = 0
                else:
                    time.sleep(0.05)
                continue

            self._fail_run = 0
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=self.cfg.face_scale_factor,
                minNeighbors=self.cfg.face_min_neighbors,
                minSize=self.cfg.face_min_size,
            )

            smiling = False
            if len(faces) > 0:
                x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
                roi = gray[y:y+h, x:x+w]
                smiles = self.smile_cascade.detectMultiScale(
                    roi,
                    scaleFactor=self.cfg.smile_scale_factor,
                    minNeighbors=self.cfg.smile_min_neighbors,
                    minSize=self.cfg.smile_min_size,
                )
                smiling = len(smiles) > 0

            # Update counters
            if smiling:
                self._smile_run += 1
                self._not_smile_run = 0
            else:
                self._not_smile_run += 1
                self._smile_run = 0

            # Stable smile state
            prev_stable = self._stable_smile
            if self._smile_run >= self.cfg.smile_on_frames:
                self._stable_smile = True
            elif self._not_smile_run >= self.cfg.not_smile_off_frames:
                self._stable_smile = False

            # Re-arm after stable not-smile
            if not self._stable_smile and self._not_smile_run >= self.cfg.not_smile_off_frames:
                self._armed = True

            now = time.time()
            cooldown_ok = (now - self._last_trigger_ts) >= self.cfg.smile_cooldown_sec

            # Trigger on rising edge of stable smile
            rising_edge = (not prev_stable) and self._stable_smile

            if self.cfg.debug and rising_edge:
                print(f"[vision] rising_edge stable_smile={self._stable_smile} armed={self._armed} cooldown_ok={cooldown_ok}")

            if self.cfg.debug and (not self._stable_smile) and self._not_smile_run == self.cfg.not_smile_off_frames:
                print("[vision] re-armed after not-smile gap")

            if rising_edge and self._armed and cooldown_ok:
                self._armed = False
                self._last_trigger_ts = now
                if self.cfg.debug:
                    print("[vision] SMILE TRIGGERED")
                self.emit_event("smile")

            # Optional debug (comment out if noisy)
            # if self.cfg.debug:
            #     print(f"[vision] smiling={smiling} stable={self._stable_smile} armed={self._armed} sr={self._smile_run} nsr={self._not_smile_run}")

            elapsed = time.time() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

        try:
            cap.release()
        except Exception:
            pass
        print("[vision] stopped")