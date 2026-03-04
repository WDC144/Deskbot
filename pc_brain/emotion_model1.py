from __future__ import annotations

from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort

# FER+ probability order (commonly documented):
# 0 neutral, 1 happy, 2 surprise, 3 sadness, 4 anger, 5 disgust, 6 fear, 7 contempt :contentReference[oaicite:1]{index=1}
FERPLUS_LABELS = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-9)


class FERPlus:
    """
    FER+ emotion classifier (ONNX).
    Input: face crop (BGR). Output: probabilities over 8 classes.
    """

    def __init__(self, model_path: Path, prefer_gpu: bool = True):
        # Preload CUDA/cuDNN/MSVC DLLs (Windows) so CUDAExecutionProvider can load.
        try:
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
        except Exception:
            pass

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if prefer_gpu else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(model_path), providers=providers)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def predict_face(self, bgr_face: np.ndarray) -> tuple[str, float, np.ndarray]:
        """
        Returns: (label, confidence, probs[8])
        """
        # FER+ expects 64x64 grayscale, shape [1,1,64,64]
        gray = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

        # IMPORTANT: use 0..255 float32 (do NOT divide by 255)
        x = gray.astype(np.float32)

        # NCHW
        x = x[None, None, :, :]

        out = self.sess.run([self.out_name], {self.in_name: x})[0]
        logits = out.reshape(-1).astype(np.float32)

        # Some exports already output probabilities; softmax is safe either way
        probs = softmax(logits)

        idx = int(np.argmax(probs))
        return FERPLUS_LABELS[idx], float(probs[idx]), probs