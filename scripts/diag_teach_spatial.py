#!/usr/bin/env python3
"""Diagnose teach_spatial.onnx raw accuracy, similarity distribution, and dev->test threshold."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "solution"))
from common import read_image_bgr  # noqa: E402
from tasks.teach import _fg_masks, _l2_normalize, _prep_bgr  # noqa: E402

TASK_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\GitHub\ForFindWork\Тестовые\chatty-cv-test")


def main():
    sess = ort.InferenceSession(str(REPO / "solution" / "models" / "teach_spatial.onnx"),
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)

    def run(split):
        base = TASK_DIR / "data" / "teach" / split
        rows = list(csv.DictReader(open(base / "labels.csv", encoding="utf-8")))
        tr_root = base / "input" / "train"
        classes = sorted(d for d in os.listdir(tr_root) if (tr_root / d).is_dir())

        protos = []
        bg_vecs = []
        for c in classes:
            imgs = [read_image_bgr(str(p)) for p in sorted((tr_root / c).glob("*.jpg"))]
            bx = np.stack([_prep_bgr(im, 224, mean, std, 1.0) for im in imgs])
            fm = sess.run(None, {iname: bx})[0]
            _, C, gh, gw = fm.shape
            masks = _fg_masks(imgs, gh, gw)
            vecs = []
            for k in range(len(imgs)):
                p = fm[k].reshape(C, -1).T
                vecs.append(_l2_normalize((masks[k][:, None] * p).sum(0, keepdims=True))[0])
                bg_w = (masks[k] == 0).astype(np.float32)
                if bg_w.sum() > 0:
                    bg_vecs.append(_l2_normalize(((bg_w / bg_w.sum())[:, None] * p).sum(0, keepdims=True))[0])
            protos.append(_l2_normalize(np.mean(vecs, 0, keepdims=True))[0])
        protos = np.stack(protos)
        bg_mu = np.mean(bg_vecs, 0, keepdims=True)

        # Also test with support-mean subtraction (removes common hand/skin/lighting!)
        p_mu = protos.mean(0, keepdims=True)
        protos_c = _l2_normalize(protos - p_mu)

        y = np.array([r["label"] for r in rows])
        km, um = y != "unknown", y == "unknown"
        q_feats = []
        for r in rows:
            im = read_image_bgr(str(base / "input" / "img" / f"{r['id']}.jpg"))
            fm = sess.run(None, {iname: _prep_bgr(im, 224, mean, std, 1.0)[None]})[0]
            q_feats.append(fm[0].reshape(fm.shape[1], -1).T)

        for tag, P, mu in [("raw_cos", protos, None), ("centered_p", protos_c, p_mu), ("centered_bg", _l2_normalize(protos - bg_mu), bg_mu)]:
            bs, bc = [], []
            for p in q_feats:
                pp = _l2_normalize(p if mu is None else p - mu)
                sims = pp @ P.T
                cls_s = np.sort(sims, axis=0)[-3:, :].mean(0)
                idx = int(cls_s.argmax())
                bs.append(float(cls_s[idx]))
                bc.append(classes[idx])
            bs, bc = np.array(bs), np.array(bc)
            u82 = float(np.percentile(bs[um], 82))
            pr = np.where(bs >= u82, bc, "unknown")
            print(f"{split:4s} {tag:12s} | RAW_kacc={(bc[km]==y[km]).mean():.4f} | k_med={np.median(bs[km]):.3f} u_med={np.median(bs[um]):.3f} | @u18%(thr={u82:.3f}): kacc={(pr[km]==y[km]).mean():.4f} uacc={(pr[um]!='unknown').mean():.4f}")

    run("dev")
    run("test")


if __name__ == "__main__":
    main()
