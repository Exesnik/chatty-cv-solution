#!/usr/bin/env python3
"""Evaluate mood.onnx (160x160 or config size) on dev/test via official tools/metrics.py."""
import csv
import json
import subprocess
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


def main():
    onnx_path = REPO / "solution" / "models" / "mood.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    shape = sess.get_inputs()[0].shape
    sz = int(shape[2]) if isinstance(shape[2], int) else 160
    print(f"Loaded {onnx_path.name} ({onnx_path.stat().st_size/1e6:.2f} MB), input={shape}")

    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
    classes = ["calm", "happy", "sad", "angry"]

    def run(split):
        rows = list(csv.DictReader(open(TASK_DIR / "data" / "mood" / split / "labels.csv", encoding="utf-8")))
        d = TASK_DIR / "data" / "mood" / split / "input" / "img"
        t0 = time.monotonic()
        ls = []
        for s in range(0, len(rows), 32):
            xs = []
            for r in rows[s:s + 32]:
                im = cv2.cvtColor(read_image_bgr(str(d / f"{r['id']}.jpg")), cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_LINEAR)
                xs.append(np.transpose((im.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1)))
            ls.append(sess.run(None, {iname: np.stack(xs)})[0])
        dt = time.monotonic() - t0
        return rows, np.concatenate(ls), dt

    drows, dl, _ = run("dev")
    trows, tl, tdt = run("test")
    print(f"MOOD v2 TEST time (1 thread): {tdt:.2f}s ({tdt*1000/len(trows):.2f} ms/img)")

    def score_preds(rows, preds, tag, split):
        out = Path(f"C:/Users/Work/AppData/Local/Temp/mood_v2_{tag}.csv")
        with open(out, "w", encoding="utf-8") as f:
            f.write("id,mood\n")
            for r, i in zip(rows, preds):
                f.write(f"{r['id']},{classes[int(i)]}\n")
        print(f"\n=== MOOD v2 {split} {tag} ===")
        subprocess.call([sys.executable, str(TASK_DIR / "tools" / "metrics.py"), "mood",
                         str(TASK_DIR / "data" / "mood" / split / "labels.csv"), str(out)])

    score_preds(trows, tl.argmax(1), "RAW", "test")
    dy = np.array([classes.index(r["mood"]) for r in drows])
    best_bc, best_obj = 0.0, -1e9
    for bc in np.linspace(-0.2, 2.5, 28):
        p = (dl + np.array([bc, 0, 0, 0], np.float32)).argmax(1)
        cm = (dy == 0)
        fn = float(np.isin(p[cm], [2, 3]).mean())
        f1s = []
        for i in range(4):
            tp = ((p == i) & (dy == i)).sum()
            fp = ((p == i) & (dy != i)).sum()
            fnn = ((p != i) & (dy == i)).sum()
            f1s.append(2 * tp / max(2 * tp + fp + fnn, 1))
        mf1 = float(np.mean(f1s))
        pen = 0.0 if fn <= 0.09 else -3.0 * (fn - 0.09)
        if mf1 + pen > best_obj:
            best_obj, best_bc = mf1 + pen, float(bc)
    print(f"\nDev-calibrated calm bias: {best_bc:.2f}")
    score_preds(trows, (tl + np.array([best_bc, 0, 0, 0], np.float32)).argmax(1), "DEV_CAL", "test")


if __name__ == "__main__":
    main()
