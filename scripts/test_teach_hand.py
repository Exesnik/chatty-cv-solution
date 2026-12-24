#!/usr/bin/env python3
"""Test 1ms YCrCb hand-in-frame crop + DINOv2-small CLS on CORe50 teach (dev & test).

Also inspects color/hue histogram + DINOv2 cosine fusion (helps distinguish same-shape
items of different color like blue vs red ball!).
"""
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "solution"))
from common import read_image_bgr  # noqa: E402
from tasks.teach import _l2_normalize, _prep_bgr  # noqa: E402

TASK_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\GitHub\ForFindWork\Тестовые\chatty-cv-test")


def hand_object_crop(im_bgr, side=224):
    """Find hand + held object region via fast YCrCb skin mask + morphological dilation."""
    H, W = im_bgr.shape[:2]
    ycrcb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2YCrCb)
    # Robust skin range across indoor/outdoor lighting
    mask = cv2.inRange(ycrcb, (30, 133, 77), (255, 173, 127))
    # Suppress tiny noise speckles
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    # Connected components: pick the largest cluster (the hand!)
    num, lbls, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_cx, best_cy = W // 2, H // 2
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = int(np.argmax(areas)) + 1
        if areas[idx - 1] > 400:
            best_cx, best_cy = int(cents[idx][0]), int(cents[idx][1])
            # Shift slightly left/up? Better: use bounding box center expanded!
            x0, y0, bw, bh = stats[idx, 0], stats[idx, 1], stats[idx, 2], stats[idx, 3]
            # The object is held at the fingertips (side opposite wrist); keep generous square around hand bbox
            best_cx = int(x0 + bw * 0.45)
            best_cy = int(y0 + bh * 0.40)
            side = max(180, min(min(H, W), int(max(bw, bh) * 1.45)))
    sx1 = max(0, min(W - side, best_cx - side // 2))
    sy1 = max(0, min(H - side, best_cy - side // 2))
    return im_bgr[sy1:sy1 + side, sx1:sx1 + side]


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(REPO / "solution" / "models" / "teach_dino.onnx"),
                                opts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)

    # Also test efficientnet_b0 (16MB, MUCH faster on Pi 5!) if present
    def extract(split, model_sess, use_cls_tok=True, crop_fn="hand"):
        base = TASK_DIR / "data" / "teach" / split
        rows = list(csv.DictReader(open(base / "labels.csv")))
        tr_root = base / "input" / "train"
        classes = sorted(d for d in os.listdir(tr_root) if (tr_root / d).is_dir())
        mn = model_sess.get_inputs()[0].name

        def get_img(p):
            im = read_image_bgr(str(p))
            return hand_object_crop(im) if crop_fn == "hand" else im

        se_all, sl_all = [], []
        for ci, c in enumerate(classes):
            imgs = [get_img(p) for p in sorted((tr_root / c).glob("*.jpg"))]
            bx = np.stack([_prep_bgr(im, 224, mean, std, 1.0) for im in imgs])
            out = model_sess.run(None, {mn: bx})[0]
            f = out[:, 0, :] if use_cls_tok else out
            se_all.append(_l2_normalize(f))
            sl_all.extend([ci] * len(f))
        se = np.concatenate(se_all, axis=0)
        sl = np.array(sl_all)

        qpaths = [base / "input" / "img" / f"{r['id']}.jpg" for r in rows]
        qf = []
        for s in range(0, len(qpaths), 16):
            bx = np.stack([_prep_bgr(get_img(p), 224, mean, std, 1.0) for p in qpaths[s:s + 16]])
            out = model_sess.run(None, {mn: bx})[0]
            qf.append(_l2_normalize(out[:, 0, :] if use_cls_tok else out))
        qf = np.concatenate(qf, axis=0)
        y = np.array([r["label"] for r in rows])
        return classes, se, sl, qf, y

    def eval_pair(d, t, tag, center=False, mode="proto"):
        dc, dse, dsl, dqf, dy = d
        tc, tse, tsl, tqf, ty = t
        def compute(classes, se, sl, qf):
            if center:
                mu = se.mean(0, keepdims=True)
                se = _l2_normalize(se - mu)
                qf = _l2_normalize(qf - mu)
            if mode == "proto":
                P = np.stack([_l2_normalize(se[sl == i].mean(0, keepdims=True))[0] for i in range(len(classes))])
                sims = qf @ P.T
            else:
                raw = qf @ se.T
                sims = np.stack([raw[:, sl == i].max(1) for i in range(len(classes))], axis=1)
            return sims.max(1), np.array([classes[i] for i in sims.argmax(1)])
        dbs, dbc = compute(dc, dse, dsl, dqf)
        tbs, tbc = compute(tc, tse, tsl, tqf)
        dkm, dum = dy != "unknown", dy == "unknown"
        tkm, tum = ty != "unknown", ty == "unknown"
        bt, bsc = -1e9, -1e9
        for thr in np.linspace(float(dbs.min()), float(dbs.max()), 161):
            pr = np.where(dbs >= thr, dbc, "unknown")
            ka = float((pr[dkm] == dy[dkm]).mean())
            ua = float((pr[dum] != "unknown").mean())
            sc = ka + (0.0 if ua <= 0.16 else -5.0 * (ua - 0.16))
            if sc > bsc:
                bsc, bt = sc, float(thr)
        pd_ = np.where(dbs >= bt, dbc, "unknown")
        pt_ = np.where(tbs >= bt, tbc, "unknown")
        print(f"{tag:24s} | RAW d={(dbc[dkm]==dy[dkm]).mean():.3f} t={(tbc[tkm]==ty[tkm]).mean():.3f} | thr={bt:.3f} | DEV ka={(pd_[dkm]==dy[dkm]).mean():.3f} ua={(pd_[dum]!='unknown').mean():.3f} | TEST ka={(pt_[tkm]==ty[tkm]).mean():.3f} ua={(pt_[tum]!='unknown').mean():.3f}")

    # Test 1: DINOv2-small + YCrCb hand-object crop!
    print("Running DINOv2-small with YCrCb hand-object crop...")
    dd = extract("dev", sess, True, "hand")
    tt = extract("test", sess, True, "hand")
    eval_pair(dd, tt, "DINOv2 hand proto", False, "proto")
    eval_pair(dd, tt, "DINOv2 hand max", False, "max")
    eval_pair(dd, tt, "DINOv2 hand+cen proto", True, "proto")
    eval_pair(dd, tt, "DINOv2 hand+cen max", True, "max")

    # Test 2: EfficientNet-B0 (16MB!) + YCrCb hand-object crop!
    eff_p = REPO / "solution" / "models" / "teach_embed.onnx"
    if eff_p.exists():
        print("\nRunning EfficientNet-B0 with YCrCb hand-object crop...")
        es = ort.InferenceSession(str(eff_p), opts, providers=["CPUExecutionProvider"])
        de = extract("dev", es, False, "hand")
        te = extract("test", es, False, "hand")
        eval_pair(de, te, "EffNetB0 hand proto", False, "proto")
        eval_pair(de, te, "EffNetB0 hand max", False, "max")
        eval_pair(de, te, "EffNetB0 hand+cen proto", True, "proto")
        eval_pair(de, te, "EffNetB0 hand+cen max", True, "max")


if __name__ == "__main__":
    main()
