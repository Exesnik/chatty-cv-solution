"""Body pose module (COCO 17 keypoints) using lightweight ONNX model.

Supports two open, Apache-2.0-friendly model styles:
  1. Single-stage anchor-free keypoint detector (e.g., YOLOv8/YOLO11-pose style output
     (1, 56, N) or (1, N, 56): [cx, cy, w, h, conf, 17*(x,y,v)]).
  2. Exported post-processed detector (boxes + scores + keypoints).

Expects:
  solution/models/pose.onnx
  solution/models/pose_config.json  (optional)

If pose.onnx is missing, exits with code 3 without writing output.
"""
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
)

DEFAULT_CONFIG: Dict = {
    "img_size": 640,
    "conf_threshold": 0.20,
    "iou_threshold": 0.55,
    "max_detections": 20,
    "format": "yolo_pose",  # (1, 56, N) or (1, N, 56)
    "num_threads": 2,
}


def _load_config(cfg_path: str) -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _letterbox(img: np.ndarray, size: int) -> Tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (size - nw) / 2.0
    pad_h = (size - nh) / 2.0
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = int(round(pad_h)), int(round(pad_w))
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, float(left), float(top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, max_det: int) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep: List[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def _decode_yolo_pose(out: np.ndarray, scale: float, pad_x: float, pad_y: float,
                      orig_w: int, orig_h: int, conf_thr: float, iou_thr: float,
                      max_det: int) -> List[Tuple[float, List[float]]]:
    pred = out[0] if out.ndim == 3 else out
    # Normalize to (N, 56)
    if pred.shape[0] == 56 and pred.shape[1] != 56:
        pred = pred.T
    scores = pred[:, 4]
    mask = scores >= conf_thr
    if not np.any(mask):
        return []
    pred = pred[mask]
    scores = scores[mask]

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = cx - bw * 0.5
    y1 = cy - bh * 0.5
    x2 = cx + bw * 0.5
    y2 = cy + bh * 0.5
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    keep = _nms(boxes, scores, iou_thr, max_det)

    results = []
    for i in keep:
        kps_raw = pred[i, 5:].reshape(17, 3)
        kps: List[float] = []
        for x, y, v in kps_raw:
            ox = float(np.clip((x - pad_x) / scale, 0.0, orig_w))
            oy = float(np.clip((y - pad_y) / scale, 0.0, orig_h))
            kps.extend([round(ox, 2), round(oy, 2), 1 if v > 0.5 else 0])
        results.append((float(scores[i]), kps))
    return results


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    onnx_file = check_model_exists(model_path("pose.onnx"))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE

    cfg = _load_config(model_path("pose_config.json"))
    img_size = int(cfg["img_size"])
    conf_thr = float(cfg["conf_threshold"])
    iou_thr = float(cfg["iou_threshold"])
    max_det = int(cfg["max_detections"])
    num_threads = int(cfg.get("num_threads", 2))

    sess = make_ort_session(onnx_file, num_threads=num_threads)
    input_name = sess.get_inputs()[0].name

    with open(os.path.join(inp, "images.json"), encoding="utf-8") as f:
        images = json.load(f)
    if isinstance(images, dict) and "images" in images:
        images = images["images"]

    img_dir = os.path.join(inp, "img")
    detections = []
    for item in images:
        img_id = item["id"]
        fn = item["file_name"]
        img = read_image_bgr(os.path.join(img_dir, fn))
        if img is None:
            continue
        oh, ow = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        canvas, scale, pad_x, pad_y = _letterbox(rgb, img_size)
        blob = np.transpose(canvas.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
        raw_out = sess.run(None, {input_name: blob})[0]
        for score, kps in _decode_yolo_pose(raw_out, scale, pad_x, pad_y, ow, oh,
                                            conf_thr, iou_thr, max_det):
            detections.append({
                "image_id": img_id,
                "category_id": 1,
                "keypoints": kps,
                "score": round(score, 5),
            })

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as g:
        json.dump(detections, g)
    return 0
