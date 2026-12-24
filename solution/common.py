"""Shared deterministic utilities and ONNX Runtime helpers for /solution/run."""
import os
import random
from typing import Optional

import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
NOT_IMPLEMENTED_CODE = 3


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)


def model_path(filename: str) -> str:
    return os.path.join(MODELS_DIR, filename)


def make_ort_session(path: str, num_threads: int = 1):
    """Create a deterministic CPU-only ONNX Runtime session."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def check_model_exists(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    return path


def read_image_bgr(path: str):
    """Read BGR image safely, handling non-ASCII/Cyrillic paths on Windows."""
    import cv2

    if os.name == "nt":
        try:
            buf = np.fromfile(path, dtype=np.uint8)
            if buf.size == 0:
                return None
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except OSError:
            return None
    return cv2.imread(path, cv2.IMREAD_COLOR)
