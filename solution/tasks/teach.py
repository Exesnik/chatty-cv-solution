"""Few-shot teach & recognize module (12 objects x 5 shots + unknown rejection).

Expects model weights at:
  solution/models/teach_embed.onnx
  solution/models/teach_config.json  (optional; overrides defaults)

If teach_embed.onnx is missing, exits with code 3 without writing output.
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
)

DEFAULT_CONFIG: Dict = {
    "img_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "batch_size": 16,
    "use_flip_tta": True,
    "center_crop_frac": 0.90,
    # Cosine similarity threshold after optional class-center subtraction
    "center_mean": True,
    "unknown_threshold": 0.35,
    # Relative threshold margin (best_sim - second_best_sim) optional guardrail
    "use_relative_scoring": False,
    "margin_threshold": 0.0,
}


def _load_config(cfg_path: str) -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def _preprocess(path: str, img_size: int, mean: np.ndarray, std: np.ndarray, crop_frac: float) -> np.ndarray:
    img = read_image_bgr(path)
    if img is None:
        return np.zeros((3, img_size, img_size), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if 0.4 < crop_frac < 1.0:
        side = int(round(min(h, w) * crop_frac))
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        img = img[y0:y0 + side, x0:x0 + side]
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = img.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def _embed_files(sess, input_name: str, paths: List[str], cfg: Dict) -> np.ndarray:
    img_size = int(cfg["img_size"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    crop_frac = float(cfg.get("center_crop_frac", 0.90))
    batch_size = max(1, int(cfg.get("batch_size", 16)))
    use_flip = bool(cfg.get("use_flip_tta", True))

    embs = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        batch = np.stack([_preprocess(p, img_size, mean, std, crop_frac) for p in chunk], axis=0)
        feat = sess.run(None, {input_name: batch})[0]
        if feat.ndim > 2:
            feat = feat.reshape(feat.shape[0], -1)
        feat = _l2_normalize(feat)
        if use_flip:
            flipped = batch[:, :, :, ::-1].copy()
            feat_f = sess.run(None, {input_name: flipped})[0]
            if feat_f.ndim > 2:
                feat_f = feat_f.reshape(feat_f.shape[0], -1)
            feat = _l2_normalize(feat + _l2_normalize(feat_f))
        embs.append(feat)
    return np.concatenate(embs, axis=0) if embs else np.zeros((0, 1), dtype=np.float32)


def _prep_bgr(im, img_size: int, mean: np.ndarray, std: np.ndarray, crop_frac: float = 1.0) -> np.ndarray:
    if im is None:
        return np.zeros((3, img_size, img_size), dtype=np.float32)
    img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if 0.4 < crop_frac < 1.0:
        side = int(round(min(h, w) * crop_frac))
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        img = img[y0:y0 + side, x0:x0 + side]
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = img.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def _fg_masks(imgs: List[np.ndarray], gh: int, gw: int) -> List[np.ndarray]:
    stack = np.stack([im.astype(np.float32) for im in imgs], axis=0)
    med = np.median(stack, axis=0)
    ms = []
    for im in imgs:
        d = np.abs(im.astype(np.float32) - med).mean(axis=2)
        d = cv2.GaussianBlur(d, (0, 0), 3.0)
        m = cv2.resize(d, (gw, gh), interpolation=cv2.INTER_AREA)
        thr = max(float(m.max()) * 0.45, 8.0)
        w = np.where(m >= thr, m, 0.0).astype(np.float32)
        if w.sum() < 1e-5:
            w = np.ones_like(m, dtype=np.float32)
        ms.append(w.reshape(-1) / float(w.sum()))
    return ms


def _run_spatial(inp: str, out: str, onnx_file: str, cfg: Dict) -> int:
    img_size = int(cfg["img_size"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    topk = max(1, int(cfg.get("topk", 3)))
    thr = float(cfg.get("unknown_threshold", 0.35))
    batch_size = max(1, int(cfg.get("batch_size", 16)))

    sess = make_ort_session(onnx_file, num_threads=1)
    input_name = sess.get_inputs()[0].name

    train_root = os.path.join(inp, "train")
    labels = sorted(d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d)))
    protos = []
    for lbl in labels:
        ldir = os.path.join(train_root, lbl)
        paths = [os.path.join(ldir, fn) for fn in sorted(os.listdir(ldir))
                 if fn.lower().endswith((".jpg", ".jpeg", ".png"))]
        imgs = [read_image_bgr(p) for p in paths]
        bx = np.stack([_prep_bgr(im, img_size, mean, std, 1.0) for im in imgs], axis=0)
        fm = sess.run(None, {input_name: bx})[0]  # (N, C, H, W)
        _, c_dim, gh, gw = fm.shape
        masks = _fg_masks(imgs, gh, gw)
        vecs = []
        for k in range(len(imgs)):
            p = fm[k].reshape(c_dim, -1).T
            vecs.append(_l2_normalize((masks[k][:, None] * p).sum(axis=0, keepdims=True))[0])
        protos.append(_l2_normalize(np.mean(vecs, axis=0, keepdims=True))[0])
    protos_mat = np.stack(protos, axis=0)  # (K, C)

    img_dir = os.path.join(inp, "img")
    q_files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["id", "label"])
        for start in range(0, len(q_files), batch_size):
            chunk = q_files[start:start + batch_size]
            bx = np.stack([_prep_bgr(read_image_bgr(os.path.join(img_dir, fn)), img_size, mean, std, 1.0)
                           for fn in chunk], axis=0)
            fm = sess.run(None, {input_name: bx})[0]
            bsz, c_dim, _, _ = fm.shape
            patches = _l2_normalize(fm.reshape(bsz, c_dim, -1).transpose(0, 2, 1))
            sims = np.einsum("bpc,kc->bpk", patches, protos_mat)
            if topk > 1:
                cls_s = np.sort(sims, axis=1)[:, -topk:, :].mean(axis=1)
            else:
                cls_s = sims.max(axis=1)
            for bi, fn in enumerate(chunk):
                idx = int(np.argmax(cls_s[bi]))
                best_sim = float(cls_s[bi, idx])
                pred = labels[idx] if best_sim >= thr else "unknown"
                w.writerow([fn.rsplit(".", 1)[0], pred])
    return 0


def _run_dino(inp: str, out: str, onnx_file: str, cfg: Dict) -> int:
    img_size = int(cfg["img_size"])
    patch_size = int(cfg.get("patch_size", 14))
    g = img_size // patch_size
    submode = cfg.get("dino_submode", "fg_max")
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    topk = max(1, int(cfg.get("topk", 5)))
    thr = float(cfg.get("unknown_threshold", 0.45))
    batch_size = max(1, int(cfg.get("batch_size", 8)))

    sess = make_ort_session(onnx_file, num_threads=1)
    input_name = sess.get_inputs()[0].name

    train_root = os.path.join(inp, "train")
    labels = sorted(d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d)))
    protos_cls, protos_fg = [], []
    for lbl in labels:
        ldir = os.path.join(train_root, lbl)
        paths = [os.path.join(ldir, fn) for fn in sorted(os.listdir(ldir))
                 if fn.lower().endswith((".jpg", ".jpeg", ".png"))]
        imgs = [read_image_bgr(p) for p in paths]
        bx = np.stack([_prep_bgr(im, img_size, mean, std, 1.0) for im in imgs], axis=0)
        tok = sess.run(None, {input_name: bx})[0]  # (5, 1+g*g, D)
        protos_cls.append(_l2_normalize(_l2_normalize(tok[:, 0, :]).mean(axis=0, keepdims=True))[0])
        masks = _fg_masks(imgs, g, g)
        fvs = [_l2_normalize((masks[k][:, None] * tok[k, 1:, :]).sum(axis=0, keepdims=True))[0]
               for k in range(len(imgs))]
        protos_fg.append(_l2_normalize(np.mean(fvs, axis=0, keepdims=True))[0])
    protos_cls_m = np.stack(protos_cls, axis=0)
    protos_fg_m = np.stack(protos_fg, axis=0)

    img_dir = os.path.join(inp, "img")
    q_files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["id", "label"])
        for start in range(0, len(q_files), batch_size):
            chunk = q_files[start:start + batch_size]
            bx = np.stack([_prep_bgr(read_image_bgr(os.path.join(img_dir, fn)), img_size, mean, std, 1.0)
                           for fn in chunk], axis=0)
            tok = sess.run(None, {input_name: bx})[0]
            cls_f = _l2_normalize(tok[:, 0, :])
            pat_f = _l2_normalize(tok[:, 1:, :])
            if submode == "cls":
                sims = cls_f @ protos_cls_m.T
            elif submode == "fg_max":
                ps = np.einsum("bpd,kd->bpk", pat_f, protos_fg_m)
                sims = np.sort(ps, axis=1)[:, -topk:, :].mean(axis=1)
            else:
                ps = np.einsum("bpd,kd->bpk", pat_f, protos_fg_m)
                s_fg = np.sort(ps, axis=1)[:, -topk:, :].mean(axis=1)
                s_cl = cls_f @ protos_cls_m.T
                sims = 0.7 * s_fg + 0.3 * s_cl
            for bi, fn in enumerate(chunk):
                idx = int(np.argmax(sims[bi]))
                pred = labels[idx] if float(sims[bi, idx]) >= thr else "unknown"
                w.writerow([fn.rsplit(".", 1)[0], pred])
    return 0


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    cfg = _load_config(model_path("teach_config.json"))
    dino_file = check_model_exists(model_path("teach_dino.onnx"))
    if cfg.get("mode") == "dino" and dino_file is not None:
        return _run_dino(inp, out, dino_file, cfg)

    spatial_file = check_model_exists(model_path("teach_spatial.onnx"))
    if cfg.get("mode") == "spatial" and spatial_file is not None:
        return _run_spatial(inp, out, spatial_file, cfg)

    onnx_file = check_model_exists(model_path("teach_embed.onnx"))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE
    sess = make_ort_session(onnx_file, num_threads=1)
    input_name = sess.get_inputs()[0].name

    train_root = os.path.join(inp, "train")
    labels = sorted(d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d)))

    # 1. Compute support embeddings (in-memory, fast few-shot enrollment)
    support_paths: List[str] = []
    support_labels: List[int] = []
    for li, lbl in enumerate(labels):
        ldir = os.path.join(train_root, lbl)
        for fn in sorted(os.listdir(ldir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                support_paths.append(os.path.join(ldir, fn))
                support_labels.append(li)
    support_embs = _embed_files(sess, input_name, support_paths, cfg)
    support_labels_arr = np.asarray(support_labels, dtype=np.int32)

    # 2. Compute query embeddings
    img_dir = os.path.join(inp, "img")
    q_files = sorted(fn for fn in os.listdir(img_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))
    q_paths = [os.path.join(img_dir, fn) for fn in q_files]
    q_embs = _embed_files(sess, input_name, q_paths, cfg)

    # Optional dataset centering (only using unlabeled support mean — zero leakage!)
    if cfg.get("center_mean", True) and len(support_embs) > 0:
        mu = support_embs.mean(axis=0, keepdims=True)
        support_embs = _l2_normalize(support_embs - mu)
        q_embs = _l2_normalize(q_embs - mu)

    # 3. Class prototypes (mean L2-normalized embedding per object)
    protos = []
    for li in range(len(labels)):
        mask = support_labels_arr == li
        protos.append(_l2_normalize(support_embs[mask].mean(axis=0, keepdims=True))[0])
    protos_mat = np.stack(protos, axis=0)  # (C, D)

    sims = q_embs @ protos_mat.T  # (N, C)
    thr = float(cfg.get("unknown_threshold", 0.35))
    margin_thr = float(cfg.get("margin_threshold", 0.0))

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["id", "label"])
        for fn, row in zip(q_files, sims):
            order = np.argsort(-row)
            best_idx = int(order[0])
            best_sim = float(row[best_idx])
            second_sim = float(row[order[1]]) if len(order) > 1 else -1.0
            if best_sim >= thr and (best_sim - second_sim) >= margin_thr:
                pred = labels[best_idx]
            else:
                pred = "unknown"
            w.writerow([fn.rsplit(".", 1)[0], pred])
    return 0
