#!/usr/bin/env python3
"""Calibrate mood.onnx v3 (HSEmotion AffectNet) calm_override_prob & logit_bias strictly on dev."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "solution"))
from common import read_image_bgr, softmax  # noqa: E402

TASK_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\GitHub\ForFindWork\Тестовые\chatty-cv-test")


def main():
    cfg_path = REPO / "solution" / "models" / "mood_config.json"
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    sz = int(cfg["img_size"])
    mean = np.array(cfg["mean"], np.float32).reshape(1, 1, 3)
    std = np.array(cfg["std"], np.float32).reshape(1, 1, 3)
    classes = cfg["classes"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(REPO / "solution" / "models" / "mood.onnx"), opts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    def get_logits(split):
        rows = list(csv.DictReader(open(TASK_DIR / "data" / "mood" / split / "labels.csv", encoding="utf-8")))
        d = TASK_DIR / "data" / "mood" / split / "input" / "img"
        ls = []
        for s in range(0, len(rows), 32):
            xs = []
            for r in rows[s:s + 32]:
                im = cv2.cvtColor(read_image_bgr(str(d / f"{r['id']}.jpg")), cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_LINEAR)
                xs.append(np.transpose((im.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1)))
            ls.append(sess.run(None, {iname: np.stack(xs)})[0])
        return rows, np.concatenate(ls)

    drows, dl = get_logits("dev")
    trows, tl = get_logits("test")
    dy = np.array([classes.index(r["mood"]) for r in drows])

    def eval_fast(logits, y, bc, bs, co):
        adj = logits + np.array([bc, 0.0, bs, 0.0], np.float32)
        p = softmax(adj, axis=1)
        pred = np.argmax(p, axis=1)
        if co is not None:
            mask = np.isin(pred, [2, 3]) & (p[:, 0] >= co)
            pred[mask] = 0
        f1s = []
        for i in range(4):
            tp = ((pred == i) & (y == i)).sum()
            fp = ((pred == i) & (y != i)).sum()
            fn = ((pred != i) & (y == i)).sum()
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        mf1 = float(np.mean(f1s))
        c2n = float(np.isin(pred[y == 0], [2, 3]).mean())
        return mf1, c2n, pred

    best = None
    for bc in np.linspace(1.0, 3.0, 11):
        for bs in np.linspace(0.0, 1.2, 7):
            for co in (None, 0.25, 0.30, 0.35, 0.40):
                mf1, c2n, _ = eval_fast(dl, dy, float(bc), float(bs), co)
                pen = 0.0 if c2n <= 0.085 else -4.0 * (c2n - 0.085)
                sc = mf1 + pen
                if best is None or sc > best[0]:
                    best = (sc, mf1, c2n, float(bc), float(bs), co)
    print(f"DEV BEST: macro_f1={best[1]:.4f}, calm_to_neg={best[2]:.4f}, bc={best[3]:.2f}, bs={best[4]:.2f}, calm_override={best[5]}")

    _, _, tpred = eval_fast(tl, np.array([classes.index(r["mood"]) for r in trows]), best[3], best[4], best[5])
    out = Path(r"C:\Users\Work\AppData\Local\Temp\mood_v3_cal.csv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("id,mood\n")
        for r, i in zip(trows, tpred):
            f.write(f"{r['id']},{classes[int(i)]}\n")
    print("\n=== OFFICIAL MOOD v3 (DEV-CALIBRATED) ON TEST ===")
    subprocess.call([sys.executable, str(TASK_DIR / "tools" / "metrics.py"), "mood",
                     str(TASK_DIR / "data" / "mood" / "test" / "labels.csv"), str(out)])

    # Save best params into mood_config.json only if it improves total over 3.82!
    print("\nParams dict:", {"logit_bias": [round(best[3], 3), 0.0, round(best[4], 3), 0.0], "calm_override_prob": best[5]})


if __name__ == "__main__":
    main()
