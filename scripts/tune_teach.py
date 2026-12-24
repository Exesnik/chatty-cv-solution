#!/usr/bin/env python3
"""Diagnostic & dev-only threshold/crop tuning for teach_embed.onnx (CORe50 few-shot)."""
import csv
import json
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


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def embed_paths(sess, iname, paths, sz=224, crop_frac=0.75, flip=False):
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
    out = []
    for s in range(0, len(paths), 32):
        xs = []
        for p in paths[s:s + 32]:
            im = cv2.cvtColor(read_image_bgr(str(p)), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            if 0.3 < crop_frac < 1.0:
                sd = int(round(min(h, w) * crop_frac))
                im = im[(h - sd) // 2:(h - sd) // 2 + sd, (w - sd) // 2:(w - sd) // 2 + sd]
            im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA)
            xs.append(np.transpose((im.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1)))
        b = np.stack(xs)
        f = l2n(sess.run(None, {iname: b})[0])
        if flip:
            ff = l2n(sess.run(None, {iname: b[:, :, :, ::-1].copy()})[0])
            f = l2n(f + ff)
        out.append(f)
    return np.concatenate(out, axis=0)


def load_split(split):
    base = TASK_DIR / "data" / "teach" / split
    rows = list(csv.DictReader(open(base / "labels.csv", encoding="utf-8")))
    train_root = base / "input" / "train"
    classes = sorted(d for d in os.listdir(train_root) if (train_root / d).is_dir())
    sp, sl = [], []
    for i, c in enumerate(classes):
        for fn in sorted(os.listdir(train_root / c)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                sp.append(train_root / c / fn)
                sl.append(i)
    qp = [base / "input" / "img" / f"{r['id']}.jpg" for r in rows]
    qy = np.array([r["label"] for r in rows])
    return classes, sp, np.array(sl), qp, qy


def eval_config(se, sl, qe, qy, classes, center=True, mode="proto", thr=None):
    if center:
        mu = se.mean(0, keepdims=True)
        se = l2n(se - mu)
        qe = l2n(qe - mu)
    if mode == "proto":
        protos = np.stack([l2n(se[sl == i].mean(0, keepdims=True))[0] for i in range(len(classes))])
        sims = qe @ protos.T
    else:
        # Max cosine similarity across the 5 shots of each class
        raw = qe @ se.T
        sims = np.stack([raw[:, sl == i].max(axis=1) for i in range(len(classes))], axis=1)
    best_s = sims.max(1)
    best_c = np.array([classes[i] for i in sims.argmax(1)])
    km = qy != "unknown"
    um = qy == "unknown"
    raw_kacc = float((best_c[km] == qy[km]).mean())
    if thr is None:
        # Tune strictly for unknown_accepted <= 0.12 (safe margin to 0.20) max known_acc
        best_t, best_sc = 0.0, -1e9
        lo, hi = float(np.percentile(best_s, 1)), float(np.percentile(best_s, 99))
        for t in np.linspace(lo, hi, 101):
            pred = np.where(best_s >= t, best_c, "unknown")
            ka = float((pred[km] == qy[km]).mean())
            ua = float((pred[um] != "unknown").mean())
            pen = 0.0 if ua <= 0.12 else -5.0 * (ua - 0.12)
            sc = ka + pen
            if sc > best_sc:
                best_sc, best_t = sc, float(t)
        thr = best_t
    pred = np.where(best_s >= thr, best_c, "unknown")
    return {
        "raw_kacc": round(raw_kacc, 4),
        "thr": round(thr, 4),
        "known_acc": round(float((pred[km] == qy[km]).mean()), 4),
        "unknown_accepted": round(float((pred[um] != "unknown").mean()), 4),
        "k_med": round(float(np.median(best_s[km])), 3),
        "u_med": round(float(np.median(best_s[um])), 3),
    }


def main():
    onnx_p = REPO / "solution" / "models" / "teach_embed.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_p), opts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    dc, dsp, dsl, dqp, dqy = load_split("dev")
    tc, tsp, tsl, tqp, tqy = load_split("test")

    for cf in (0.90, 0.70, 0.55):
        t0 = time.monotonic()
        dse = embed_paths(sess, iname, dsp, 224, cf, False)
        dqe = embed_paths(sess, iname, dqp, 224, cf, False)
        tse = embed_paths(sess, iname, tsp, 224, cf, False)
        tqe = embed_paths(sess, iname, tqp, 224, cf, False)
        dt = time.monotonic() - t0
        for center in (True, False):
            for mode in ("proto", "max"):
                dr = eval_config(dse, dsl, dqe, dqy, dc, center=center, mode=mode, thr=None)
                tr = eval_config(tse, tsl, tqe, tqy, tc, center=center, mode=mode, thr=dr["thr"])
                print(f"cf={cf:.2f} center={str(center):5s} mode={mode:5s} ({dt:.1f}s) | dev={dr} | test={tr}")


if __name__ == "__main__":
    main()
