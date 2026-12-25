#!/usr/bin/env python3
"""Quick local evaluator: runs solution/run and scores output via official tools/metrics.py.

Usage:
  python scripts/eval_local.py --task-dir "C:/GitHub/ForFindWork/Тестовые/chatty-cv-test" --task age --split test
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

LABELS = {
    "asd": "faces.csv",
    "age": "labels.csv",
    "mood": "labels.csv",
    "gestures": "labels.csv",
    "pose": "keypoints.json",
    "teach": "labels.csv",
    "notebook": "labels.csv",
}
OUT_FILES = {
    "age": "age.csv",
    "mood": "mood.csv",
    "gestures": "gestures.csv",
    "pose": "pose.json",
    "teach": "teach.csv",
    "notebook": "notebook.csv",
    "asd_av": "asd_av.csv",
    "asd_v": "asd_v.csv",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True, help="Path to extracted chatty-cv-test directory")
    ap.add_argument("--task", required=True, choices=["age", "mood", "gestures", "pose", "teach", "notebook", "asd"])
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--variant", default="av", choices=["av", "v"])
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_script = os.path.join(repo_root, "solution", "run")
    metrics_script = os.path.join(args.task_dir, "tools", "metrics.py")

    split_dir = os.path.join(args.task_dir, "data", args.task, args.split)
    inp_dir = os.path.join(split_dir, "input")
    labels_path = os.path.join(split_dir, LABELS[args.task])

    key = f"asd_{args.variant}" if args.task == "asd" else args.task
    out_dir = args.out_dir or tempfile.mkdtemp(prefix=f"chatty_eval_{key}_")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, OUT_FILES[key])

    cmd = [sys.executable, run_script, args.task, inp_dir, out_file]
    if args.task == "asd":
        cmd += ["--variant", args.variant]

    print("Running:", " ".join(cmd))
    t0 = time.monotonic()
    rc = subprocess.call(cmd)
    dt = time.monotonic() - t0
    print(f"Exit code: {rc}, elapsed: {dt:.2f}s (host CPU, NOT Pi 5)")
    if rc != 0:
        return rc

    mcmd = [sys.executable, metrics_script, args.task, labels_path, out_file]
    if args.task == "asd" and args.variant == "v":
        mcmd.append("--video-only")
    print("Scoring:", " ".join(mcmd))
    return subprocess.call(mcmd)


if __name__ == "__main__":
    sys.exit(main())
