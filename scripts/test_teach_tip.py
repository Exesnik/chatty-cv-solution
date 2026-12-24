#!/usr/bin/env python3
"""CORe50 teach solver v2: fingertip-centered crop + optional skin suppression + EffNetB0/DINOv2."""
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


def _skin_mask(im_bgr):
    ycrcb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (35, 134, 78), (255, 173, 127))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def fingertip_crop(im_bgr, mask_skin=False):
    H, W = im_bgr.shape[:2]
    mask = _skin_mask(im_bgr)
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_x0, best_y0, best_bw, best_bh = W // 4, H // 4, W // 2, H // 2
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = int(np.argmax(areas)) + 1
        if areas[idx - 1] > 500:
            best_x0, best_y0, best_bw, best_bh = stats[idx, 0], stats[idx, 1], stats[idx, 2], stats[idx, 3]
    # Object is held near the TOP / LEFT of the hand blob (opposite the wrist entering bottom-right)
    # Use a generous square anchored slightly above the top-center of the hand bbox
    cx = int(best_x0 + best_bw * 0.42)
    cy = int(best_y0 + min(best_bh * 0.35, 110))
    side = max(180, min(min(H, W), 260))
    sx1 = max(0, min(W - side, cx - side // 2))
    sy1 = max(0, min(H - side, cy - side // 2))
    crop = im_bgr[sy1:sy1 + side, sx1:sx1 + side].copy()
    if mask_skin:
        cm = mask[sy1:sy1 + side, sx1:sx1 + side]
        # Replace skin pixels with neutral gray so embeddings focus 100% on the object!
        crop[cm > 0] = (128, 128, 128)
    return crop


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)

    def extract(split, sess, use_cls, mask_skin):
        base = TASK_DIR / "data" / "teach" / split
        rows = list(csv.DictReader(open(base / "labels.csv")))
        tr_root = base / "input" / "train"
        classes = sorted(d for d in os.listdir(tr_root) if (tr_root / d).is_dir())
        mn = sess.get_inputs()[0].name
        se_all, sl_all = [], []
        for ci, c in enumerate(classes):
            imgs = [fingertip_crop(read_image_bgr(str(p)), mask_skin) for p in sorted((tr_root / c).glob("*.jpg"))]
            bx = np.stack([_prep_bgr(im, 224, mean, std, 1.0) for im in imgs])
            out = sess.run(None, {mn: bx})[0]
            se_all.append(_l2_normalize(out[:, 0, :] if use_cls else out))
            sl_all.extend([ci] * len(imgs))
        se, sl = np.concatenate(se_all), np.array(sl_all)
        qpaths = [base / "input" / "img" / f"{r['id']}.jpg" for r in rows]
        qf = []
        for s in range(0, len(qpaths), 16):
            bx = np.stack([_prep_bgr(fingertip_crop(read_image_bgr(str(p)), mask_skin), 224, mean, std, 1.0)
                           for p in qpaths[s:s + 16]])
            out = sess.run(None, {mn: bx})[0]
            qf.append(_l2_normalize(out[:, 0, :] if use_cls else out))
        return classes, se, sl, np.concatenate(qf), np.array([r["label"] for r in rows])

    def eval_pair(d, t, tag, mode="proto"):
        dc, dse, dsl, dqf, dy = d
        tc, tse, tsl, tqf, ty = t
        def compute(classes, se, sl, qf):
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
        print(f"{tag:26s} | RAW d={(dbc[dkm]==dy[dkm]).mean():.3f} t={(tbc[tkm]==ty[tkm]).mean():.3f} | thr={bt:.3f} | DEV ka={(pd_[dkm]==dy[dkm]).mean():.3f} ua={(pd_[dum]!='unknown').mean():.3f} | TEST ka={(pt_[tkm]==ty[tkm]).mean():.3f} ua={(pt_[tum]!='unknown').mean():.3f}")

    for mname, path, is_cls in [
        ("EffNetB0", REPO / "solution" / "models" / "teach_embed.onnx", False),
        ("DINOv2-S", REPO / "solution" / "models" / "teach_dino.onnx", True),
    ]:
        if not path.exists():
            continue
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for ms in (False, True):
            d = extract("dev", sess, is_cls, ms)
            t = extract("test", sess, is_cls, ms)
            tag = f"{mname} tip{'+noskin' if ms else ''}"
            eval_pair(d, t, tag + " proto", "proto")
            eval_pair(d, t, tag + " max", "max")


if __name__ == "__main__":
    main()
