#!/usr/bin/env python3
"""Pack selected splits from extracted chatty-cv-test into small zip archives for private Google Drive / Colab.

IMPORTANT: Never commit these zips to git, and NEVER train on `test`!
Usage:
  python scripts/package_data_for_colab.py --task-dir "C:/GitHub/ForFindWork/Тестовые/chatty-cv-test" --out-dir "./colab_bundles"
"""
import argparse
import os
import zipfile


DEFAULT_TASKS = ("age", "mood", "gestures", "pose", "teach")


def zip_dir(src_dir: str, zip_path: str, arc_prefix: str):
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for root, _, files in os.walk(src_dir):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, src_dir)
                zf.write(full, os.path.join(arc_prefix, rel).replace("\\", "/"))
                count += 1
    mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Created {zip_path}: {count} files, {mb:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    ap.add_argument("--include-test", action="store_true",
                    help="Also pack test split for evaluation ONLY (never train on test!).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    splits = ["dev", "test"] if args.include_test else ["dev"]

    for split in splits:
        zp = os.path.join(args.out_dir, f"chatty_{split}_images.zip")
        total = 0
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
            for t in tasks:
                sdir = os.path.join(args.task_dir, "data", t, split)
                if not os.path.isdir(sdir):
                    continue
                for root, _, files in os.walk(sdir):
                    for fn in sorted(files):
                        full = os.path.join(root, fn)
                        rel = os.path.relpath(full, os.path.join(args.task_dir, "data"))
                        zf.write(full, os.path.join("data", rel).replace("\\", "/"))
                        total += 1
        mb = os.path.getsize(zp) / (1024 * 1024)
        print(f"Created {zp}: {total} files, {mb:.1f} MB")


if __name__ == "__main__":
    main()
