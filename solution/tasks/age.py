"""Age group classification task (child / teen / adult).

Expects model weights at:
  solution/models/age.onnx
  solution/models/age_config.json  (optional; overrides defaults)

If age.onnx is missing, exits with code 3 without writing output.
"""
import csv
import json
import os
from typing import Dict, List

import cv2
import numpy as np

from common import (
    NOT_IMPLEMENTED_CODE,
    check_model_exists,
    make_ort_session,
    model_path,
    read_image_bgr,
    seed_everything,
)

DEFAULT_CONFIG: Dict = {
    "img_size": 128,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "classes": ["child", "teen", "adult"],
    "logit_bias": [0.0, 0.0, 0.0],
    "temperature": 1.0,
    "batch_size": 32,
}


def _load_config(cfg_path: str) -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _preprocess(path: str, img_size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    img = read_image_bgr(path)
    if img is None:
        return np.zeros((3, img_size, img_size), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if h != img_size or w != img_size:
        interp = cv2.INTER_AREA if (h > img_size or w > img_size) else cv2.INTER_LINEAR
        img = cv2.resize(img, (img_size, img_size), interpolation=interp)
    arr = img.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    onnx_file = check_model_exists(model_path("age.onnx"))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE

    cfg = _load_config(model_path("age_config.json"))
    classes: List[str] = list(cfg["classes"])
    img_size = int(cfg["img_size"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    logit_bias = np.asarray(cfg["logit_bias"], dtype=np.float32).reshape(1, -1)
    temperature = max(float(cfg.get("temperature", 1.0)), 1e-4)
    batch_size = max(1, int(cfg.get("batch_size", 32)))

    sess = make_ort_session(onnx_file, num_threads=1)
    input_name = sess.get_inputs()[0].name

    img_dir = os.path.join(inp, "img")
    files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["id", "age_group"])
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            batch = np.stack(
                [_preprocess(os.path.join(img_dir, fn), img_size, mean, std) for fn in chunk],
                axis=0,
            )
            logits = sess.run(None, {input_name: batch})[0]
            adj = (logits / temperature) + logit_bias
            preds = np.argmax(adj, axis=1)
            for fn, idx in zip(chunk, preds):
                w.writerow([fn.rsplit(".", 1)[0], classes[int(idx)]])
    return 0
