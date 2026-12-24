"""Hand gesture recognition module (9 gestures + no_gesture).

Supports TWO modes controlled by gestures_config.json:
  1. mode = "classifier" (default): full-frame CNN classifier (gestures.onnx).
  2. mode = "yolo_det": official HaGRIDv2 YOLOv10n gesture detector (gestures_det.onnx)
     — runs directly on 640x480 robot camera frames, maps detected gestures to Chatty's
     9 target classes (palm=stop, like, dislike, ok, peace, fist, one, point, call) or no_gesture!
     Handles both end-to-end YOLOv10 output (1, 300, 6: [x1,y1,x2,y2,score,cls]) and standard
     YOLO output (1, 4+C, N).

If required model file is missing, exits with code 3 without writing output.
"""
import csv
import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

from common import (
    NOT_IMPLEMENTED_CODE,
    check_model_exists,
    make_ort_session,
    model_path,
    read_image_bgr,
    seed_everything,
    softmax,
)

DEFAULT_CONFIG: Dict = {
    "mode": "classifier",
    "img_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "classes": ["palm", "like", "dislike", "ok", "peace", "fist", "one", "point", "call", "no_gesture"],
    "logit_bias": [0.0] * 10,
    "temperature": 1.0,
    "batch_size": 16,
    "gesture_min_prob": 0.0,
    # YOLO detector fields (mode == "yolo_det")
    "conf_threshold": 0.35,
    "palm_threshold": 0.30,
    "det_class_map": {},  # str(class_id) -> Chatty label
}


def _load_config(cfg_path: str) -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _letterbox(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = rs
    return canvas


def _run_yolo_det(inp: str, out: str, onnx_file: str, cfg: Dict) -> int:
    img_size = int(cfg["img_size"])
    conf_thr = float(cfg.get("conf_threshold", 0.35))
    palm_thr = float(cfg.get("palm_threshold", conf_thr))
    class_map: Dict[int, str] = {int(k): v for k, v in cfg.get("det_class_map", {}).items()}
    per_class_thr: Dict[str, float] = cfg.get("per_class_thr", {})
    use_rgb = bool(cfg.get("rgb", True))

    sess = make_ort_session(onnx_file, num_threads=1)
    input_name = sess.get_inputs()[0].name

    img_dir = os.path.join(inp, "img")
    files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["id", "gesture"])
        for fn in files:
            im = read_image_bgr(os.path.join(img_dir, fn))
            if im is None:
                w.writerow([fn.rsplit(".", 1)[0], "no_gesture"])
                continue
            if use_rgb:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            canvas = _letterbox(im, img_size)
            blob = np.transpose(canvas.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
            raw = sess.run(None, {input_name: blob})[0]
            pred_label = "no_gesture"
            best_score = -1.0

            if raw.ndim == 3 and raw.shape[2] == 6:
                # YOLOv10 end-to-end: (1, 300, 6) => [x1, y1, x2, y2, score, class_id]
                dets = raw[0]
                for d in dets:
                    sc = float(d[4])
                    cid = int(round(float(d[5])))
                    lbl = class_map.get(cid)
                    if lbl is None or lbl == "no_gesture":
                        continue
                    thr = float(per_class_thr.get(lbl, palm_thr if lbl == "palm" else conf_thr))
                    if sc >= thr and sc > best_score:
                        best_score = sc
                        pred_label = lbl
            elif raw.ndim == 3:
                # Standard YOLOv8/11: (1, 4+C, N) or (1, N, 4+C)
                arr = raw[0]
                if arr.shape[0] < arr.shape[1]:
                    arr = arr.T
                cls_scores = arr[:, 4:]
                cids = np.argmax(cls_scores, axis=1)
                scs = cls_scores[np.arange(len(arr)), cids]
                for cid, sc in zip(cids, scs):
                    lbl = class_map.get(int(cid))
                    if lbl is None or lbl == "no_gesture":
                        continue
                    thr = float(per_class_thr.get(lbl, palm_thr if lbl == "palm" else conf_thr))
                    if float(sc) >= thr and float(sc) > best_score:
                        best_score = float(sc)
                        pred_label = lbl

            w.writerow([fn.rsplit(".", 1)[0], pred_label])
    return 0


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
    cfg = _load_config(model_path("gestures_config.json"))
    det_file = check_model_exists(model_path("gestures_det.onnx"))
    if cfg.get("mode") == "yolo_det" and det_file is not None:
        return _run_yolo_det(inp, out, det_file, cfg)

    onnx_file = check_model_exists(model_path("gestures.onnx"))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE

    classes: List[str] = list(cfg["classes"])
    img_size = int(cfg["img_size"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    logit_bias = np.asarray(cfg["logit_bias"], dtype=np.float32).reshape(1, -1)
    temperature = max(float(cfg.get("temperature", 1.0)), 1e-4)
    batch_size = max(1, int(cfg.get("batch_size", 16)))
    min_prob = float(cfg.get("gesture_min_prob", 0.0))
    ng_idx = classes.index("no_gesture") if "no_gesture" in classes else -1

    sess = make_ort_session(onnx_file, num_threads=1)
    input_name = sess.get_inputs()[0].name

    img_dir = os.path.join(inp, "img")
    files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["id", "gesture"])
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            batch = np.stack(
                [_preprocess(os.path.join(img_dir, fn), img_size, mean, std) for fn in chunk],
                axis=0,
            )
            logits = sess.run(None, {input_name: batch})[0]
            adj = (logits / temperature) + logit_bias
            probs = softmax(adj, axis=1)
            preds = np.argmax(probs, axis=1)
            for fn, idx, p in zip(chunk, preds, probs):
                pred_idx = int(idx)
                if ng_idx >= 0 and pred_idx != ng_idx and float(p[pred_idx]) < min_prob:
                    pred_idx = ng_idx
                w.writerow([fn.rsplit(".", 1)[0], classes[pred_idx]])
    return 0
