#!/usr/bin/env python3
"""Calibrate age.onnx logit_bias strictly on dev split, then report official dev & test recalls."""
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "solution"))
from common import read_image_bgr  # noqa: E402

TASK_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\GitHub\ForFindWork\Тестовые\chatty-cv-test")


def main():
    cfg_path = REPO / "solution" / "models" / "age_config.json"
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    mean = np.array(cfg["mean"], np.float32).reshape(1, 1, 3)
    std = np.array(cfg["std"], np.float32).reshape(1, 1, 3)
    sz = int(cfg["img_size"])
    classes = cfg["classes"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(REPO / "solution" / "models" / "age.onnx"), opts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    def run_logits(split):
        rows = list(csv.DictReader(open(TASK_DIR / "data" / "age" / split / "labels.csv", encoding="utf-8")))
        d = TASK_DIR / "data" / "age" / split / "input" / "img"
        ls = []
        for s in range(0, len(rows), 64):
            xs = []
            for r in rows[s:s + 64]:
                im = cv2.cvtColor(read_image_bgr(str(d / f"{r['id']}.jpg")), cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_LINEAR)
                xs.append(np.transpose((im.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1)))
            ls.append(sess.run(None, {iname: np.stack(xs)})[0])
        y = np.array([classes.index(r["age_group"]) for r in rows])
        return np.concatenate(ls), y

    dl, dy = run_logits("dev")
    tl, ty = run_logits("test")

    def rec(y, p):
        return [float((p[y == i] == i).mean()) for i in range(3)]

    print("RAW dev :", [round(x, 4) for x in rec(dy, dl.argmax(1))], "ba=", round(float(np.mean(rec(dy, dl.argmax(1)))), 4))
    print("RAW test:", [round(x, 4) for x in rec(ty, tl.argmax(1))], "ba=", round(float(np.mean(rec(ty, tl.argmax(1)))), 4))

    cands = []
    for bc in np.linspace(0.5, 2.5, 21):
        for bt in np.linspace(-0.5, 1.0, 16):
            b = np.array([bc, bt, 0.0], np.float32)
            rc, rt, ra = rec(dy, (dl + b).argmax(1))
            margin = min(rc - 0.85, rt - 0.40, ra - 0.90)
            cands.append((margin, (rc + rt + ra) / 3.0, b.tolist(), (rc, rt, ra)))
    cands.sort(reverse=True)
    print("\nTop 8 dev biases (by min margin to child>=0.85, teen>=0.40, adult>=0.90):")
    for c in cands[:8]:
        b = np.array(c[2], np.float32)
        tr = rec(ty, (tl + b).argmax(1))
        print(f"  margin={c[0]:+.4f} bias={[round(x,2) for x in c[2]]} dev={[round(x,4) for x in c[3]]} ba={c[1]:.4f} | test={[round(x,4) for x in tr]} ba={sum(tr)/3:.4f}")


if __name__ == "__main__":
    main()
