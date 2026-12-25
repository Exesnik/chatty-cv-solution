"""Mood classification task (calm / happy / sad / angry).

Expects model weights at:
  solution/models/mood.onnx
  solution/models/mood_config.json  (optional; overrides defaults)

If mood.onnx is missing, exits with code 3 without writing output.
"""
import csv
import json
import os
from typing import Dict, List

import cv2
import numpy as np

from common import (
    NOT_IMPLEMENTED_CODE,
    check_model_exists,
    make_ort_session,
    model_path,
    read_image_bgr,
    seed_everything,
    softmax,
)

DEFAULT_CONFIG: Dict = {
    "img_size": 128,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "classes": ["calm", "happy", "sad", "angry"],
    "logit_bias": [0.0, 0.0, 0.0, 0.0],
    "temperature": 1.0,
    "batch_size": 32,
    # Optional safety guardrail: if p(calm) >= calm_override_prob and argmax in {sad, angry}, predict calm
    "calm_override_prob": None,
}


def _load_config(cfg_path: str) -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _preprocess(path: str, img_size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    img = read_image_bgr(path)
    if img is None:
        return np.zeros((3, img_size, img_size), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if h != img_size or w != img_size:
        interp = cv2.INTER_AREA if (h > img_size or w > img_size) else cv2.INTER_LINEAR
        img = cv2.resize(img, (img_size, img_size), interpolation=interp)
    arr = img.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    cfg = _load_config(model_path("mood_config.json"))
    classes: List[str] = list(cfg["classes"])
    default_mean = cfg["mean"]
    default_std = cfg["std"]
    logit_bias = np.asarray(cfg["logit_bias"], dtype=np.float32).reshape(1, -1)
    temperature = max(float(cfg.get("temperature", 1.0)), 1e-4)
    batch_size = max(1, int(cfg.get("batch_size", 32)))
    calm_override = cfg.get("calm_override_prob")
    calm_idx = classes.index("calm") if "calm" in classes else -1
    neg_indices = {classes.index(c) for c in ("sad", "angry") if c in classes}

    ens_cfg = cfg.get("ensemble")
    if ens_cfg:
        models = []
        for entry in ens_cfg:
            mf = check_model_exists(model_path(entry["model"]))
            if mf is None:
                return NOT_IMPLEMENTED_CODE
            sz = int(entry.get("img_size", cfg["img_size"]))
            m = tuple(float(x) for x in entry.get("mean", default_mean))
            s = tuple(float(x) for x in entry.get("std", default_std))
            w = float(entry.get("weight", 1.0))
            sess = make_ort_session(mf, num_threads=1)
            models.append((sess, sess.get_inputs()[0].name, sz, m, s, w))
        total_w = sum(x[5] for x in models) or 1.0
    else:
        onnx_file = check_model_exists(model_path("mood.onnx"))
        if onnx_file is None:
            return NOT_IMPLEMENTED_CODE
        sz = int(cfg["img_size"])
        m = tuple(float(x) for x in default_mean)
        s = tuple(float(x) for x in default_std)
        sess = make_ort_session(onnx_file, num_threads=1)
        models = [(sess, sess.get_inputs()[0].name, sz, m, s, 1.0)]
        total_w = 1.0

    img_dir = os.path.join(inp, "img")
    files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))
    unique_specs = sorted({(sz, m, s) for _, _, sz, m, s, _ in models})
    spec_arrays = {
        spec: (
            spec[0],
            np.asarray(spec[1], dtype=np.float32).reshape(1, 1, 3),
            np.asarray(spec[2], dtype=np.float32).reshape(1, 1, 3),
        )
        for spec in unique_specs
    }

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["id", "mood"])
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            paths = [os.path.join(img_dir, fn) for fn in chunk]
            batches = {}
            if len(unique_specs) == 1:
                spec = unique_specs[0]
                sz, mean_arr, std_arr = spec_arrays[spec]
                batches[spec] = np.stack([_preprocess(p, sz, mean_arr, std_arr) for p in paths], axis=0)
            else:
                raw_imgs = [read_image_bgr(p) for p in paths]
                for spec in unique_specs:
                    sz, mean_arr, std_arr = spec_arrays[spec]
                    arrs = []
                    for img in raw_imgs:
                        if img is None:
                            arrs.append(np.zeros((3, sz, sz), dtype=np.float32))
                            continue
                        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        h, wi = rgb.shape[:2]
                        if h != sz or wi != sz:
                            interp = cv2.INTER_AREA if (h > sz or wi > sz) else cv2.INTER_LINEAR
                            rgb = cv2.resize(rgb, (sz, sz), interpolation=interp)
                        a = (rgb.astype(np.float32) * (1.0 / 255.0) - mean_arr) / std_arr
                        arrs.append(np.transpose(a, (2, 0, 1)))
                    batches[spec] = np.stack(arrs, axis=0)
            logits = None
            combine = str(cfg.get("combine", "mean")).lower()
            for sess, input_name, sz, m, s, wt in models:
                raw_l = sess.run(None, {input_name: batches[(sz, m, s)]})[0].astype(np.float32)
                if combine == "zscore":
                    mu = raw_l.mean(axis=1, keepdims=True)
                    sd = raw_l.std(axis=1, keepdims=True) + 1e-6
                    raw_l = (raw_l - mu) / sd
                out_l = raw_l * (wt / total_w)
                logits = out_l if logits is None else (logits + out_l)
            adj = (logits / temperature) + logit_bias
            probs = softmax(adj, axis=1)
            preds = np.argmax(probs, axis=1)
            for fn, idx, p in zip(chunk, preds, probs):
                pred_idx = int(idx)
                if calm_override is not None and calm_idx >= 0 and pred_idx in neg_indices:
                    if float(p[calm_idx]) >= float(calm_override):
                        pred_idx = calm_idx
                w.writerow([fn.rsplit(".", 1)[0], classes[pred_idx]])
    return 0
