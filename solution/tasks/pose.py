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


def _yolox_grids_strides(img_sz: int = 416, strides: Tuple[int, ...] = (8, 16, 32)):
    grids, expanded = [], []
    for s in strides:
        hs, ws = img_sz // s, img_sz // s
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        g = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(g)
        expanded.append(np.full((*g.shape[:2], 1), s))
    return (
        np.concatenate(grids, 1).astype(np.float32),
        np.concatenate(expanded, 1).astype(np.float32),
    )


def _get_affine_pair(center: Tuple[float, float], scale: Tuple[float, float], out_wh: Tuple[int, int]):
    ow, oh = out_wh
    cx, cy = center
    sw, sh = scale
    aspect = ow / float(oh)
    if sw > sh * aspect:
        sh = sw / aspect
    else:
        sw = sh * aspect
    src = np.array(
        [
            [cx - sw * 0.5, cy - sh * 0.5],
            [cx + sw * 0.5, cy - sh * 0.5],
            [cx - sw * 0.5, cy + sh * 0.5],
        ],
        dtype=np.float32,
    )
    dst = np.array([[0, 0], [ow, 0], [0, oh]], dtype=np.float32)
    return cv2.getAffineTransform(src, dst), cv2.getAffineTransform(dst, src)


def _run_rtmpose_topdown(inp: str, out: str, cfg: Dict) -> int:
    det_file = check_model_exists(model_path(cfg.get("det_model", "pose_det.onnx")))
    pose_file = check_model_exists(model_path(cfg.get("pose_model", "pose.onnx")))
    if det_file is None or pose_file is None:
        return NOT_IMPLEMENTED_CODE

    det_sz = int(cfg.get("det_size", 416))
    conf_thr = float(cfg.get("conf_threshold", 0.10))
    iou_thr = float(cfg.get("iou_threshold", 0.55))
    max_det = int(cfg.get("max_detections", 10))
    min_area = float(cfg.get("min_area", 0.0))
    expand = float(cfg.get("expand", 1.25))
    num_threads = int(cfg.get("num_threads", 2))
    vis_thr = float(cfg.get("vis_threshold", 0.20))

    det_sess = make_ort_session(det_file, num_threads=num_threads)
    det_in = det_sess.get_inputs()[0].name
    pose_sess = make_ort_session(pose_file, num_threads=num_threads)
    pose_in = pose_sess.get_inputs()[0].name

    grids, strides = _yolox_grids_strides(det_sz)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
    inv_std = (1.0 / np.array([58.395, 57.12, 57.375], dtype=np.float32)).reshape(1, 1, 3)
    pad_buf = np.full((det_sz, det_sz, 3), 114, dtype=np.uint8)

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
        ih, iw = img.shape[:2]
        r = min(det_sz / float(ih), det_sz / float(iw))
        nh, nw = int(ih * r), int(iw * r)
        pad_buf.fill(114)
        pad_buf[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = np.transpose(pad_buf.astype(np.float32), (2, 0, 1))[None, ...]

        pred_out = det_sess.run(None, {det_in: blob})[0]
        pred_out[..., :2] = (pred_out[..., :2] + grids) * strides
        pred_out[..., 2:4] = np.exp(np.clip(pred_out[..., 2:4], -10.0, 10.0)) * strides
        pred = pred_out[0]
        scores = pred[:, 4] * pred[:, 5]
        mask = scores >= conf_thr
        if not np.any(mask):
            continue
        pred, scores = pred[mask], scores[mask]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1) / r
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(iw))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(ih))
        keep = _nms(boxes, scores, iou_thr, max_det)

        crops_meta = []
        crops_blobs = []
        for ki in keep:
            x1, y1, x2, y2 = boxes[ki]
            if min_area > 0.0 and (x2 - x1) * (y2 - y1) < min_area:
                continue
            bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            sw, sh = max(1.0, (x2 - x1) * expand), max(1.0, (y2 - y1) * expand)
            M, Minv = _get_affine_pair((bcx, bcy), (sw, sh), (192, 256))
            crop = cv2.warpAffine(img, M, (192, 256), flags=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            crops_blobs.append(np.transpose((rgb - mean) * inv_std, (2, 0, 1)))
            crops_meta.append((float(scores[ki]), Minv))

        if not crops_blobs:
            continue

        batch_dim = pose_sess.get_inputs()[0].shape[0]
        use_batch = bool(cfg.get("batch_pose", not isinstance(batch_dim, int)))
        if use_batch and len(crops_blobs) > 1:
            simcc_x_all, simcc_y_all = pose_sess.run(None, {pose_in: np.stack(crops_blobs, axis=0)})
        else:
            xs_list, ys_list = [], []
            for cb in crops_blobs:
                sx, sy = pose_sess.run(None, {pose_in: cb[None, ...]})
                xs_list.append(sx[0])
                ys_list.append(sy[0])
            simcc_x_all = np.stack(xs_list, axis=0)
            simcc_y_all = np.stack(ys_list, axis=0)

        for idx_p, (det_score, Minv) in enumerate(crops_meta):
            sx_p, sy_p = simcc_x_all[idx_p], simcc_y_all[idx_p]
            xl = np.argmax(sx_p, axis=-1)
            yl = np.argmax(sy_p, axis=-1)
            vx = np.max(sx_p, axis=-1)
            vy = np.max(sy_p, axis=-1)
            vals = np.minimum(vx, vy)
            pts = np.stack([xl * 0.5, yl * 0.5, np.ones(17)], axis=1).astype(np.float32)
            orig = pts @ Minv.T
            k_mean = float(np.mean(np.clip(vals, 0.0, 1.0)))
            score = det_score * (0.3 + 0.7 * k_mean)
            kps: List[float] = []
            for (ox, oy), v in zip(orig, vals):
                kps.extend([round(float(ox), 2), round(float(oy), 2), 1 if v > vis_thr else 0])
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


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    cfg = _load_config(model_path("pose_config.json"))
    if str(cfg.get("mode", "")).lower() == "rtmpose_topdown":
        return _run_rtmpose_topdown(inp, out, cfg)
    onnx_file = check_model_exists(model_path("pose.onnx"))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE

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
