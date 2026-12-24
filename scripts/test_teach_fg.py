#!/usr/bin/env python3
"""Smart background-aware object cropping + patch matching for CORe50 teach task.

Key insight from inspecting CORe50 frames:
  - 85% of the frame is static background; the hand-held object is only ~5-10% and moves off-center!
  - In `train/<label>/`, all 5 shots share the same background while the object/hand moves.
  - Using pixel-wise median difference (`|img - median|`), we isolate the exact foreground object crop!
  - In `img/` (query), we run a fast grid of multi-scale crops (no background assumptions) and take
    the max similarity to the foreground-cropped support objects (using a tight object mask!).
"""
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "solution"))
from common import read_image_bgr  # noqa: E402

TASK_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\GitHub\ForFindWork\Тестовые\chatty-cv-test")
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def prep_img(im_bgr, sz=224):
    rgb = cv2.cvtColor(cv2.resize(im_bgr, (sz, sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return np.transpose((rgb.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))


def foreground_crop_from_group(imgs):
    """Extract tight square crop of moving object in each frame using group median background."""
    stack = np.stack([im.astype(np.float32) for im in imgs], axis=0)
    med = np.median(stack, axis=0)
    crops = []
    H, W = imgs[0].shape[:2]
    for im in imgs:
        diff = np.abs(im.astype(np.float32) - med).mean(axis=2)
        diff = cv2.GaussianBlur(diff, (0, 0), 3.0)
        thr = max(12.0, float(np.percentile(diff, 92)))
        mask = (diff >= thr).astype(np.uint8) * 255
        ys, xs = np.where(mask > 0)
        if xs.size < 100:
            crops.append(im)
            continue
        x1, x2 = int(np.percentile(xs, 5)), int(np.percentile(xs, 95))
        y1, y2 = int(np.percentile(ys, 5)), int(np.percentile(ys, 95))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        side = max(140, int(max(x2 - x1, y2 - y1) * 1.45))
        sx1 = max(0, min(W - side, cx - side // 2))
        sy1 = max(0, min(H - side, cy - side // 2))
        sx2 = min(W, sx1 + side)
        sy2 = min(H, sy1 + side)
        crops.append(im[sy1:sy2, sx1:sx2])
    return crops


def query_grid_crops(im, side=224, stride=104):
    """Fast overlapping crops covering the entire 640x480 frame so off-center objects are caught cleanly."""
    H, W = im.shape[:2]
    crops = []
    ys = list(range(0, max(1, H - side + 1), stride))
    xs = list(range(0, max(1, W - side + 1), stride))
    if ys[-1] != H - side and H > side:
        ys.append(H - side)
    if xs[-1] != W - side and W > side:
        xs.append(W - side)
    for y in ys:
        for x in xs:
            crops.append(im[y:y + side, x:x + side])
    return crops


def run_split(sess, iname, split):
    base = TASK_DIR / "data" / "teach" / split
    rows = list(csv.DictReader(open(base / "labels.csv", encoding="utf-8")))
    train_root = base / "input" / "train"
    classes = sorted(d for d in os.listdir(train_root) if (train_root / d).is_dir())

    # 1. Support: foreground-isolate each object across its 5 shots!
    s_embs, s_lbls = [], []
    for ci, c in enumerate(classes):
        paths = sorted((train_root / c).glob("*.jpg"))
        imgs = [read_image_bgr(str(p)) for p in paths]
        fg_crops = foreground_crop_from_group(imgs)
        batch = np.stack([prep_img(cr, 224) for cr in fg_crops])
        f = l2n(sess.run(None, {iname: batch})[0])
        s_embs.append(f)
        s_lbls.extend([ci] * len(f))
    se = np.concatenate(s_embs, axis=0)
    sl = np.array(s_lbls)
    protos = np.stack([l2n(se[sl == i].mean(0, keepdims=True))[0] for i in range(len(classes))])

    # 2. Query: multi-crop grid per frame -> max similarity over (crop, class)
    best_s, best_c = [], []
    t0 = time.monotonic()
    for r in rows:
        im = read_image_bgr(str(base / "input" / "img" / f"{r['id']}.jpg"))
        # 2x4 = 8 tight crops + 1 full center context = 9 crops
        crops = query_grid_crops(im, side=224, stride=140)
        batch = np.stack([prep_img(cr, 224) for cr in crops])
        qf = l2n(sess.run(None, {iname: batch})[0])  # (G, D)
        sims_p = qf @ protos.T  # (G, C)
        sims_cls = sims_p.max(axis=0)  # best crop for each class
        idx = int(sims_cls.argmax())
        best_s.append(float(sims_cls[idx]))
        best_c.append(classes[idx])
    dt = time.monotonic() - t0
    best_s = np.array(best_s)
    best_c = np.array(best_c)
    qy = np.array([r["label"] for r in rows])
    km, um = qy != "unknown", qy == "unknown"
    raw_kacc = float((best_c[km] == qy[km]).mean())
    return raw_kacc, best_s, best_c, qy, km, um, dt


def main():
    onnx_p = REPO / "solution" / "models" / "teach_embed.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_p), opts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    dr = run_split(sess, iname, "dev")
    tr = run_split(sess, iname, "test")
    print(f"DEV raw_kacc={dr[0]:.4f} ({dr[6]:.1f}s) | TEST raw_kacc={tr[0]:.4f} ({tr[6]:.1f}s)")
    # Tune thr strictly on dev for unknown_accepted <= 0.12
    best_t, best_sc = 0.0, -1e9
    for t in np.linspace(0.15, 0.85, 141):
        p = np.where(dr[1] >= t, dr[2], "unknown")
        ka = float((p[dr[4]] == dr[3][dr[4]]).mean())
        ua = float((p[dr[5]] != "unknown").mean())
        pen = 0.0 if ua <= 0.12 else -5.0 * (ua - 0.12)
        if ka + pen > best_sc:
            best_sc, best_t = ka + pen, float(t)
    pd_ = np.where(dr[1] >= best_t, dr[2], "unknown")
    pt_ = np.where(tr[1] >= best_t, tr[2], "unknown")
    print(f"DEV  thr={best_t:.3f}: known_acc={(pd_[dr[4]]==dr[3][dr[4]]).mean():.4f}, unknown_acc={(pd_[dr[5]]!='unknown').mean():.4f}, k_med={np.median(dr[1][dr[4]]):.3f}, u_med={np.median(dr[1][dr[5]]):.3f}")
    print(f"TEST thr={best_t:.3f}: known_acc={(pt_[tr[4]]==tr[3][tr[4]]).mean():.4f}, unknown_acc={(pt_[tr[5]]!='unknown').mean():.4f}, k_med={np.median(tr[1][tr[4]]):.3f}, u_med={np.median(tr[1][tr[5]]):.3f}")


if __name__ == "__main__":
    main()
