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

    smile_consecutive_frames: int = 3
    smile_cooldown_sec: float = 8.0

    face_scale_factor: float = 1.2
    face_min_neighbors: int = 5
    face_min_size: tuple[int, int] = (90, 90)

    smile_scale_factor: float = 1.7
    smile_min_neighbors: int = 20
    smile_min_size: tuple[int, int] = (25, 25)

    backend: str = "dshow"
    reopen_after_failures: int = 30
    reopen_sleep_sec: float = 0.5


class VisionSmileTrigger:
    def __init__(
        self,
        emit_event: Callable[[str], None],
        cfg: Optional[VisionConfig] = None,
    ):
        self.cfg = cfg or VisionConfig()
        self.emit_event = emit_event

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._smile_run = 0
        self._last_smile_ts = 0.0
        self._fail_run = 0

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
                roi = gray[y : y + h, x : x + w]
                smiles = self.smile_cascade.detectMultiScale(
                    roi,
                    scaleFactor=self.cfg.smile_scale_factor,
                    minNeighbors=self.cfg.smile_min_neighbors,
                    minSize=self.cfg.smile_min_size,
                )
                smiling = len(smiles) > 0

            if smiling:
                self._smile_run += 1
            else:
                self._smile_run = 0

            now = time.time()
            if (
                self._smile_run >= self.cfg.smile_consecutive_frames
                and (now - self._last_smile_ts) > self.cfg.smile_cooldown_sec
            ):
                self._last_smile_ts = now
                self._smile_run = 0
                self.emit_event("smile")

            elapsed = time.time() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

        try:
            cap.release()
        except Exception:
            pass
        print("[vision] stopped")