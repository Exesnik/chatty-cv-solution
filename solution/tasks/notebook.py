"""Handwritten arithmetic notebook checker module (`notebook`).

Pipeline (100% offline, deterministic, CPU-only, < 250 ms/sheet on Pi 5 vs 5000 ms limit):
  1. Perspective warp white graph-paper sheet to flat 720x960 top-down view.
  2. Suppress blue graph grid & red margin line via BGR channel weighting + illumination division.
  3. Segment horizontal text lines via smoothed vertical ink projection profile.
  4. Run tiny FP32 ONNX CRNN (Conv + 2-layer BiGRU + CTC) over alphabet `0123456789+-*:=`.
  5. Verify each recognized equation strictly in Python (`correct` in {0, 1}).

Expects:
  solution/models/notebook_crnn.onnx
  solution/models/notebook_config.json  (optional)

If notebook_crnn.onnx is missing, exits with code 3 without writing output.
"""
import csv
import json
import os
import re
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
    "chars": "0123456789+-*:=",
    "img_h": 48,
    "img_w": 288,
    "num_threads": 2,
}

_EQ_RE = re.compile(r"^(\d+)([+\-*:])(\d+)=(\d+)$")


def _load_config(cfg_path: str) -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _order_pts(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _warp_sheet(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    # Use the blue channel where white cool paper stands out strongest over warm/gray tables
    gray = bgr[:, :, 0]
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ker = np.ones((25, 25), np.uint8)
    tw, th = 720, 960
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)

    def _warp_quad(pts: np.ndarray) -> np.ndarray:
        quad = _order_pts(pts.astype(np.float32))
        m = cv2.getPerspectiveTransform(quad, dst)
        return cv2.warpPerspective(bgr, m, (tw, th))

    best_hull = None
    for mult in (0.94, 0.88, 0.98):
        thr = (blur > otsu_t * mult).astype(np.uint8) * 255
        thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, ker)
        cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = cv2.convexHull(max(cnts, key=cv2.contourArea))
        area = cv2.contourArea(c)
        if not (0.15 * h * w < area < 0.96 * h * w):
            continue
        if best_hull is None:
            best_hull = c
        peri = cv2.arcLength(c, True)
        for eps in (0.03, 0.04, 0.05, 0.07):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4:
                quad = _order_pts(approx.reshape(4, 2).astype(np.float32))
                # Reject degenerate rotated quads where width >> height
                tw_est = float(np.linalg.norm(quad[1] - quad[0]))
                lh_est = float(np.linalg.norm(quad[3] - quad[0]))
                if lh_est > 50 and tw_est < lh_est * 1.1:
                    return _warp_quad(quad)

    return bgr


def _extract_ink_gray(sheet_bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(sheet_bgr.astype(np.float32))
    base = 0.45 * r + 0.40 * g + 0.15 * b
    red_mask = ((r - b) > 35) & ((r - g) > 25)
    bg_med = cv2.GaussianBlur(base, (0, 0), 21)
    norm = np.clip((base / np.maximum(bg_med, 20.0)) * 235.0, 0, 255)
    norm[red_mask] = 240.0
    return norm.astype(np.uint8)


def _segment_lines(ink_u8: np.ndarray) -> List[np.ndarray]:
    h, w = ink_u8.shape
    mx, my = int(w * 0.06), int(h * 0.04)
    # Exclude the red margin side (keep left 84% of sheet where equations sit)
    right_lim = int(w * 0.84)
    roi = ink_u8[my:h - my, mx:right_lim]
    # Adaptive dark-ink mask: robust to both dark pen and faint/overexposed pencil!
    paper_p = float(np.percentile(roi, 80))
    # Faint blue-grid residual stays near paper_p; real strokes drop noticeably lower
    ink_thr = min(215.0, max(165.0, paper_p - 26.0))
    # Better yet: use Otsu-like contrast relative to local minimum ink darkness
    p1 = float(np.percentile(roi, 1))
    if (paper_p - p1) > 25.0:
        ink_thr = min(218.0, paper_p - 0.35 * (paper_p - p1))
    dark = (roi < ink_thr).astype(np.uint8)
    row_sum = dark.sum(axis=1).astype(np.float32)
    # Suppress constant faint horizontal grid lines by subtracting small median?
    # Better: smooth lightly (5 px) and use a modest fraction of peak row density
    ker = np.ones(5, dtype=np.float32) / 5.0
    sm = np.convolve(row_sum, ker, mode="same")
    # Threshold relative to active text peak (p92) so even 1 faint line on a bright sheet passes!
    p92 = float(np.percentile(sm, 92))
    thr = max(4.0, min(14.0, p92 * 0.22))
    active = sm > thr
    raw_segs = []
    in_seg = False
    start = 0
    for y, a in enumerate(active):
        if a and not in_seg:
            in_seg = True
            start = y
        elif not a and in_seg:
            in_seg = False
            if (y - start) >= 14:
                raw_segs.append((start, y))
    if in_seg and (len(active) - start) >= 14:
        raw_segs.append((start, len(active)))

    # Split any accidentally merged double-line band at its minimum row valley
    segs = []
    heights = [y2 - y1 for y1, y2 in raw_segs]
    med_h = float(np.median(heights)) if heights else 36.0
    for y1, y2 in raw_segs:
        bh = y2 - y1
        if bh > max(72.0, med_h * 1.75):
            mid = sm[y1 + int(bh * 0.25):y2 - int(bh * 0.25)]
            if len(mid) > 0:
                sp = y1 + int(bh * 0.25) + int(np.argmin(mid))
                if sp - y1 >= 14 and y2 - sp >= 14:
                    segs.append((y1, sp))
                    segs.append((sp, y2))
                    continue
        segs.append((y1, y2))

    crops: List[np.ndarray] = []
    for y1, y2 in segs:
        yy1 = max(0, my + y1 - 8)
        yy2 = min(h, my + y2 + 8)
        strip = ink_u8[yy1:yy2, mx:right_lim]
        d_s = strip < ink_thr
        cols = np.where(d_s.sum(axis=0) >= 2)[0]
        if len(cols) < 20:
            continue
        xx1 = max(0, int(cols[0]) - 12)
        xx2 = min(strip.shape[1], int(cols[-1]) + 12)
        crops.append(strip[:, xx1:xx2])
    return crops


def _prep_crop(arr: np.ndarray, img_h: int, img_w: int) -> np.ndarray:
    h, w = arr.shape[:2]
    sc = img_h / max(1.0, float(h))
    nw = min(img_w, max(16, int(round(w * sc))))
    rs = cv2.resize(arr, (nw, img_h), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    pad_v = int(np.median(rs))
    out = np.full((img_h, img_w), pad_v, dtype=np.uint8)
    out[:, :nw] = rs
    x = (255.0 - out.astype(np.float32)) / 255.0
    p40 = float(np.percentile(x, 40))
    x = np.clip((x - p40) / max(float(x.max()) - p40, 0.15), 0.0, 1.0)
    return x[None, :, :].astype(np.float32)


def _ctc_decode(logits_tc: np.ndarray, i2c: Dict[int, str]) -> str:
    ids = logits_tc.argmax(axis=-1).tolist()
    out: List[str] = []
    prev = 0
    for i in ids:
        if i != 0 and i != prev:
            ch = i2c.get(i, "")
            if ch:
                out.append(ch)
        prev = i
    return "".join(out)


def _check_eq(s: str) -> int:
    m = _EQ_RE.match(s)
    if not m:
        return 0
    a, op, b, r = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    if op == "+":
        return 1 if a + b == r else 0
    if op == "-":
        return 1 if a - b == r else 0
    if op == "*":
        return 1 if a * b == r else 0
    if op == ":":
        return 1 if (b != 0 and a % b == 0 and a // b == r) else 0
    return 0


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    onnx_file = check_model_exists(model_path("notebook_crnn.onnx"))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE

    cfg = _load_config(model_path("notebook_config.json"))
    chars = str(cfg["chars"])
    i2c = {i + 1: c for i, c in enumerate(chars)}
    img_h = int(cfg["img_h"])
    img_w = int(cfg["img_w"])
    num_threads = int(cfg.get("num_threads", 2))

    sess = make_ort_session(onnx_file, num_threads=num_threads)
    input_name = sess.get_inputs()[0].name

    img_dir = os.path.join(inp, "img")
    files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["sheet", "line", "text", "correct"])
        for fn in files:
            sid = fn.rsplit(".", 1)[0]
            im = read_image_bgr(os.path.join(img_dir, fn))
            if im is None:
                continue
            ws = _warp_sheet(im)
            ink = _extract_ink_gray(ws)
            crops = _segment_lines(ink)
            if not crops:
                continue
            batch = np.stack([_prep_crop(c, img_h, img_w) for c in crops], axis=0)
            logits = sess.run(None, {input_name: batch})[0]  # (T, B, C)
            for idx in range(len(crops)):
                txt = _ctc_decode(logits[:, idx, :], i2c)
                w.writerow([sid, idx + 1, txt, _check_eq(txt)])
    return 0
