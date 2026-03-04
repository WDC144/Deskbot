from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from pc_brain.emotion_model import FERPlus, FERPLUS_LABELS


@dataclass
class EmotionWatcherConfig:
    camera_index: int = 0
    backend: str = "dshow"
    fps: float = 12.0
    frame_width: int = 1280
    frame_height: int = 720

    yunet_model_path: Path = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"

    score_thresh: float = 0.6
    nms_thresh: float = 0.3
    top_k: int = 500

    pad_ratio: float = 0.35
    force_square: bool = True

    min_conf: float = 0.40
    sad_min_conf: float = 0.30
    stable_frames: int = 2
    cooldown_sec: float = 1.2

    promote_sad_if_neutral_sad_gt: float = 0.28

    # debug stream settings
    debug_stream: bool = True
    debug_stream_every_n: int = 2   # encode/send JPEG every N frames (performance)

    debug: bool = False
    debug_every_n: int = 1


class EmotionWatcher:
    def __init__(
        self,
        emit_event: Callable[[str], None],
        model_path: Path,
        cfg: Optional[EmotionWatcherConfig] = None,
        prefer_gpu: bool = True,
        debug_hook: Optional[Callable[[bytes, dict], None]] = None,
    ):
        self.emit_event = emit_event
        self.cfg = cfg or EmotionWatcherConfig()
        self.model = FERPlus(model_path, prefer_gpu=prefer_gpu)
        self.debug_hook = debug_hook

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._last_emit_ts = 0.0
        self._cand_label: Optional[str] = None
        self._cand_run = 0
        self._frame_i = 0

        if not self.cfg.yunet_model_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {self.cfg.yunet_model_path}\n"
                f"Expected: pc_brain/models/face_detection_yunet_2023mar.onnx"
            )

        self.detector = cv2.FaceDetectorYN_create(
            str(self.cfg.yunet_model_path),
            "",
            (self.cfg.frame_width, self.cfg.frame_height),
            self.cfg.score_thresh,
            self.cfg.nms_thresh,
            self.cfg.top_k,
        )

        self._sad_i = FERPLUS_LABELS.index("sadness")
        self._neu_i = FERPLUS_LABELS.index("neutral")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[emotion] watcher started (YuNet)")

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

    def _debug_print(self, msg: str) -> None:
        if not self.cfg.debug:
            return
        if self._frame_i % max(1, self.cfg.debug_every_n) == 0:
            print(msg)

    @staticmethod
    def _clamp(x: int, lo: int, hi: int) -> int:
        return max(lo, min(x, hi))

    def _pad_and_square(self, x: int, y: int, w: int, h: int, W: int, H: int) -> tuple[int, int, int, int]:
        pad_w = int(w * self.cfg.pad_ratio)
        pad_h = int(h * self.cfg.pad_ratio)
        x0 = x - pad_w
        y0 = y - pad_h
        x1 = x + w + pad_w
        y1 = y + h + pad_h

        if self.cfg.force_square:
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            side = max(x1 - x0, y1 - y0)
            x0 = cx - side // 2
            x1 = x0 + side
            y0 = cy - side // 2
            y1 = y0 + side

        x0 = self._clamp(x0, 0, W - 1)
        y0 = self._clamp(y0, 0, H - 1)
        x1 = self._clamp(x1, x0 + 1, W)
        y1 = self._clamp(y1, y0 + 1, H)

        return x0, y0, x1 - x0, y1 - y0

    def _send_debug(self, frame_bgr: np.ndarray, meta: dict) -> None:
        if not self.cfg.debug_stream or self.debug_hook is None:
            return
        if self._frame_i % max(1, self.cfg.debug_stream_every_n) != 0:
            return

        # draw bbox overlay if present
        bbox = meta.get("bbox")
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)

        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return
        self.debug_hook(buf.tobytes(), meta)

    def _loop(self) -> None:
        cap = self._open_camera()
        if not cap.isOpened():
            print("[emotion] ERROR: could not open webcam. Try camera_index=1.")
            return

        dt = 1.0 / max(1.0, self.cfg.fps)

        while not self._stop.is_set():
            t0 = time.time()
            self._frame_i += 1

            ok, frame = cap.read()
            if not ok or frame is None:
                self._debug_print("[emotion] NO_FRAME")
                time.sleep(0.05)
                continue

            H, W = frame.shape[:2]
            self.detector.setInputSize((W, H))
            _, faces = self.detector.detect(frame)

            if faces is None or len(faces) == 0:
                self._cand_label = None
                self._cand_run = 0
                meta = {"bbox": None, "label": None, "conf": 0.0, "top2": []}
                self._send_debug(frame, meta)
            else:
                faces = np.asarray(faces)
                best = faces[np.argmax(faces[:, 4])]
                x, y, w, h = map(int, best[:4])

                x, y, w, h = self._pad_and_square(x, y, w, h, W, H)
                face_bgr = frame[y:y + h, x:x + w]

                label, conf, probs = self.model.predict_face(face_bgr)

                # sadness promotion
                if label == "neutral" and probs[self._sad_i] > self.cfg.promote_sad_if_neutral_sad_gt:
                    label = "sadness"
                    conf = float(probs[self._sad_i])

                top2 = np.argsort(-probs)[:2]
                top2_str = [f"{FERPLUS_LABELS[i]}={probs[i]:.2f}" for i in top2]

                min_conf = self.cfg.sad_min_conf if label == "sadness" else self.cfg.min_conf

                meta = {"bbox": [x, y, w, h], "label": label, "conf": float(conf), "top2": top2_str}
                self._send_debug(frame, meta)

                if conf < min_conf:
                    self._cand_label = None
                    self._cand_run = 0
                else:
                    if self._cand_label == label:
                        self._cand_run += 1
                    else:
                        self._cand_label = label
                        self._cand_run = 1

                    now = time.time()
                    cooldown_ok = (now - self._last_emit_ts) >= self.cfg.cooldown_sec
                    if cooldown_ok and self._cand_run >= self.cfg.stable_frames:
                        self._last_emit_ts = now
                        self._cand_run = 0
                        self.emit_event(f"emotion:{label}")

            elapsed = time.time() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

        try:
            cap.release()
        except Exception:
            pass
        print("[emotion] stopped")