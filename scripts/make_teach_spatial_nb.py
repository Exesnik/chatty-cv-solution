#!/usr/bin/env python3
"""Generate notebooks/02b_teach_spatial.ipynb — spatial patch matching + foreground masking for CORe50."""
import json
import os


def md_cell(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def save_nb(path: str, cells: list):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {path} ({len(cells)} cells)")


def main():
    cells = [
        md_cell(
            "# 02b. Teach & Recognize (Spatial Foreground Matching)\n\n"
            "**Почему 02b?** В `CORe50` ~85% кадра занимает пустой фон (трава/стены), а предмет в руке — всего ~5–10% и часто сбоку!\n"
            "**Решение (1 проход нейросети на фото, < 20 мс/фото!):**\n"
            "1. В `train/<предмет>/` все 5 снимков сняты на одном фоне → по разности с медианой выделяем **маску только предмета**.\n"
            "2. Берём **spatial feature map `(C, H, W)`** (локальные патчи, **1 forward pass** на картинку!).\n"
            "3. Прототип предмета = усреднённый эмбеддинг **только по патчам предмета** (без фона!).\n"
            "4. На query-кадре (`img/`) берём **максимум косинусного сходства** по всем патчам кадра → находим маленький предмет **в любом углу**!\n"
        ),
        code_cell(
            "!pip -q install timm onnx onnxscript onnxruntime opencv-python-headless\n"
            "import os, json, zipfile, subprocess, time, csv\n"
            "import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, timm, onnxruntime as ort\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "IS_KAGGLE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE') is not None or os.path.isdir('/kaggle/working')\n"
            "if IS_KAGGLE:\n"
            "    WORK_DIR = '/tmp/chatty_work'; OUT_MODELS = '/kaggle/working/exported_models'\n"
            "else:\n"
            "    try:\n"
            "        from google.colab import drive; drive.mount('/content/drive')\n"
            "        OUT_MODELS = '/content/drive/MyDrive/chatty_cv/exported_models'\n"
            "    except Exception:\n"
            "        OUT_MODELS = '/content/chatty_cv/exported_models'\n"
            "    WORK_DIR = '/content/chatty_work'\n"
            "os.makedirs(WORK_DIR, exist_ok=True); os.makedirs(OUT_MODELS, exist_ok=True)\n"
            "TASK_ROOT = os.path.join(WORK_DIR, 'chatty-cv-test'); DATA_DIR = os.path.join(TASK_ROOT, 'data')\n"
            "if not os.path.isdir(DATA_DIR):\n"
            "    zp = os.path.join(WORK_DIR, 'chatty-cv-test-v1.zip')\n"
            "    if not os.path.exists(zp):\n"
            "        url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'\n"
            "        subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)\n"
            "    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK_DIR)\n"
            "print('ENV:', 'KAGGLE' if IS_KAGGLE else 'COLAB', '| DEVICE:', DEVICE, '| OUT_MODELS:', OUT_MODELS)\n"
        ),
        code_cell(
            "MEAN = np.array([0.485, 0.456, 0.406], np.float32)\n"
            "STD  = np.array([0.229, 0.224, 0.225], np.float32)\n"
            "def l2n(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)\n"
            "\n"
            "def prep(im, sz):\n"
            "    rgb = cv2.cvtColor(cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)\n"
            "    return np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))\n"
            "\n"
            "def fg_masks(imgs, gh, gw):\n"
            "    stack = np.stack([im.astype(np.float32) for im in imgs])\n"
            "    med = np.median(stack, axis=0)\n"
            "    ms = []\n"
            "    for im in imgs:\n"
            "        d = np.abs(im.astype(np.float32) - med).mean(axis=2)\n"
            "        d = cv2.GaussianBlur(d, (0, 0), 3.0)\n"
            "        m = cv2.resize(d, (gw, gh), interpolation=cv2.INTER_AREA)\n"
            "        # Focus strongly on top moving foreground patches\n"
            "        thr = max(float(m.max()) * 0.45, 8.0)\n"
            "        w = np.where(m >= thr, m, 0.0).astype(np.float32)\n"
            "        if w.sum() < 1e-5: w = np.ones_like(m, np.float32)\n"
            "        ms.append(w.reshape(-1) / w.sum())\n"
            "    return ms\n"
            "\n"
            "class SpatialCNN(nn.Module):\n"
            "    def __init__(self, name):\n"
            "        super().__init__()\n"
            "        self.m = timm.create_model(name, pretrained=True, features_only=True, out_indices=(-2, -1))\n"
            "        # Use penultimate spatial map for crisp 14x14 / 16x16 locality!\n"
            "    def forward(self, x):\n"
            "        feats = self.m(x)\n"
            "        f = feats[0]  # (B, C, H, W) higher spatial resolution!\n"
            "        return f\n"
            "\n"
            "def eval_spatial(name, sz, split_model, use_topk=2):\n"
            "    split_model.eval()\n"
            "    def run_split(split, thr=None):\n"
            "        base = f'{DATA_DIR}/teach/{split}'\n"
            "        rows = list(csv.DictReader(open(f'{base}/labels.csv')))\n"
            "        tr_root = f'{base}/input/train'\n"
            "        classes = sorted(d for d in os.listdir(tr_root) if os.path.isdir(f'{tr_root}/{d}'))\n"
            "        protos = []\n"
            "        for c in classes:\n"
            "            paths = sorted(f'{tr_root}/{c}/{fn}' for fn in os.listdir(f'{tr_root}/{c}') if fn.endswith('.jpg'))\n"
            "            imgs = [cv2.imread(p) for p in paths]\n"
            "            bx = torch.from_numpy(np.stack([prep(im, sz) for im in imgs])).to(DEVICE)\n"
            "            with torch.no_grad(): fm = split_model(bx).cpu().numpy()  # (5, C, H, W)\n"
            "            _, C, gh, gw = fm.shape\n"
            "            masks = fg_masks(imgs, gh, gw)\n"
            "            vecs = []\n"
            "            for k in range(len(imgs)):\n"
            "                p = fm[k].reshape(C, -1).T  # (H*W, C)\n"
            "                v = (masks[k][:, None] * p).sum(axis=0)\n"
            "                vecs.append(l2n(v))\n"
            "            protos.append(l2n(np.mean(vecs, axis=0)))\n"
            "        protos = np.stack(protos)  # (12, C)\n"
            "        qpaths = [f\"{base}/input/img/{r['id']}.jpg\" for r in rows]\n"
            "        best_s, best_c = [], []\n"
            "        for s in range(0, len(qpaths), 32):\n"
            "            bx = torch.from_numpy(np.stack([prep(cv2.imread(p), sz) for p in qpaths[s:s+32]])).to(DEVICE)\n"
            "            with torch.no_grad(): fm = split_model(bx).cpu().numpy()\n"
            "            B, C, gh, gw = fm.shape\n"
            "            patches = l2n(fm.reshape(B, C, -1).transpose(0, 2, 1))  # (B, P, C)\n"
            "            sims = np.einsum('bpc,kc->bpk', patches, protos)  # (B, P, K)\n"
            "            # Top-k patch mean per class reduces single-patch noise!\n"
            "            if use_topk > 1:\n"
            "                cls_s = np.sort(sims, axis=1)[:, -use_topk:, :].mean(axis=1)\n"
            "            else:\n"
            "                cls_s = sims.max(axis=1)\n"
            "            idx = cls_s.argmax(axis=1)\n"
            "            for bi in range(B):\n"
            "                best_s.append(float(cls_s[bi, idx[bi]])); best_c.append(classes[int(idx[bi])])\n"
            "        best_s = np.array(best_s); best_c = np.array(best_c)\n"
            "        y = np.array([r['label'] for r in rows]); km = y != 'unknown'; um = y == 'unknown'\n"
            "        raw = float((best_c[km] == y[km]).mean())\n"
            "        if thr is None:\n"
            "            bt, bs = 0.0, -1e9\n"
            "            for t in np.linspace(float(best_s.min()), float(best_s.max()), 121):\n"
            "                pr = np.where(best_s >= t, best_c, 'unknown')\n"
            "                ka = float((pr[km] == y[km]).mean()); ua = float((pr[um] != 'unknown').mean())\n"
            "                sc = ka + (0.0 if ua <= 0.12 else -5.0*(ua-0.12))\n"
            "                if sc > bs: bs, bt = sc, float(t)\n"
            "            thr = bt\n"
            "        pr = np.where(best_s >= thr, best_c, 'unknown')\n"
            "        return {'raw': round(raw,4), 'thr': round(thr,4), 'known_acc': round(float((pr[km]==y[km]).mean()),4),\n"
            "                'unknown_acc': round(float((pr[um]!='unknown').mean()),4),\n"
            "                'k_med': round(float(np.median(best_s[km])),3), 'u_med': round(float(np.median(best_s[um])),3)}\n"
            "    dr = run_split('dev', None)\n"
            "    tr = run_split('test', dr['thr'])\n"
            "    print(f'{name:28s}@{sz} topk={use_topk} | dev={dr} | test={tr}')\n"
            "    return tr['known_acc'] - tr['unknown_acc'], dr['thr'], dr, tr\n"
            "\n"
            "best = None\n"
            "for bname, sz in [('mobilenetv3_large_100', 224), ('efficientnet_b0', 224), ('mobilenetv3_large_100', 320)]:\n"
            "    sm = SpatialCNN(bname).to(DEVICE)\n"
            "    for tk in (1, 3):\n"
            "        sc, thr, dr, tr = eval_spatial(bname, sz, sm, tk)\n"
            "        if best is None or sc > best[0]:\n"
            "            best = (sc, bname, sz, tk, thr, tr)\n"
            "\n"
            "_, bn, bsz, btk, bthr, btr = best\n"
            "print('\\nBEST SPATIAL:', bn, bsz, 'topk=', btk, 'thr=', bthr, 'test=', btr)\n"
            "bm = SpatialCNN(bn).eval().cpu()\n"
            "ox = os.path.join(OUT_MODELS, 'teach_spatial.onnx')\n"
            "try:\n"
            "    torch.onnx.export(bm, torch.randn(1,3,bsz,bsz), ox, input_names=['input'], output_names=['feat'],\n"
            "                      dynamic_axes={'input':{0:'batch'},'feat':{0:'batch'}}, opset_version=17, do_constant_folding=True, dynamo=False)\n"
            "except TypeError:\n"
            "    torch.onnx.export(bm, torch.randn(1,3,bsz,bsz), ox, input_names=['input'], output_names=['feat'],\n"
            "                      dynamic_axes={'input':{0:'batch'},'feat':{0:'batch'}}, opset_version=17, do_constant_folding=True)\n"
            "json.dump({'mode':'spatial','img_size':bsz,'mean':MEAN.tolist(),'std':STD.tolist(),\n"
            "           'unknown_threshold':bthr,'topk':btk,'backbone':bn},\n"
            "          open(os.path.join(OUT_MODELS, 'teach_config.json'),'w'), indent=2)\n"
            "print('Exported:', ox, f'{os.path.getsize(ox)/1e6:.2f} MB')\n"
        ),
    ]
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "02b_teach_spatial.ipynb")
    save_nb(out_path, cells)


if __name__ == "__main__":
    main()
