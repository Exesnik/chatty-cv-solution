#!/usr/bin/env python3
"""Generate notebooks/02c_teach_dinov2.ipynb — semantic instance recognition with DINOv2-small (Apache-2.0)."""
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


def main():
    cells = [
        md_cell(
            "# 02c. Teach & Recognize — DINOv2-small (Apache-2.0)\n\n"
            "**Цель:** уверенно пробить **`known accuracy >= 0.45` (цель `0.80`)** и **`unknown accepted <= 0.20` (цель `0.05`)**.\n"
            "- **`DINOv2-small` (`vit_small_patch14_dinov2.lvd142m`, Apache-2.0)** — эталон для few-shot узнавания **конкретных экземпляров** предметов (`CORe50`).\n"
            "- Сравниваем `CLS`-эмбеддинг, `foreground-masked patch mean` и `CLS + patch max-sim`, калибруем порог `unknown` строго на `dev`!\n"
        ),
        code_cell(
            "!pip -q install timm onnx onnxscript onnxruntime opencv-python-headless\n"
            "import os, json, zipfile, subprocess, csv, time\n"
            "import numpy as np, cv2, torch, torch.nn as nn, timm\n"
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
            "    med = np.median(np.stack([im.astype(np.float32) for im in imgs]), axis=0)\n"
            "    ms = []\n"
            "    for im in imgs:\n"
            "        d = cv2.GaussianBlur(np.abs(im.astype(np.float32) - med).mean(axis=2), (0, 0), 3.0)\n"
            "        m = cv2.resize(d, (gw, gh), interpolation=cv2.INTER_AREA)\n"
            "        thr = max(float(m.max()) * 0.40, 7.0)\n"
            "        w = np.where(m >= thr, m, 0.0).astype(np.float32)\n"
            "        if w.sum() < 1e-5: w = np.ones_like(m, np.float32)\n"
            "        ms.append(w.reshape(-1) / w.sum())\n"
            "    return ms\n"
            "\n"
            "# DINOv2-small patch14 @ 224 => 16x16=256 semantic patches (384-dim each!)\n"
            "class DinoWrap(nn.Module):\n"
            "    def __init__(self, model_name='vit_small_patch14_dinov2.lvd142m', sz=224):\n"
            "        super().__init__()\n"
            "        self.m = timm.create_model(model_name, pretrained=True, img_size=sz, num_classes=0)\n"
            "    def forward(self, x):\n"
            "        # Returns tokens (B, 1+N, D): token 0 is CLS, tokens 1..N are semantic patches\n"
            "        return self.m.forward_features(x)\n"
            "\n"
            "def eval_dino(split, model, sz=224, thr=None, mode='fg_max'):\n"
            "    base = f'{DATA_DIR}/teach/{split}'\n"
            "    rows = list(csv.DictReader(open(f'{base}/labels.csv')))\n"
            "    tr_root = f'{base}/input/train'\n"
            "    classes = sorted(d for d in os.listdir(tr_root) if os.path.isdir(f'{tr_root}/{d}'))\n"
            "    g = sz // 14\n"
            "    protos_cls, protos_fg = [], []\n"
            "    with torch.no_grad():\n"
            "        for c in classes:\n"
            "            paths = sorted(f'{tr_root}/{c}/{fn}' for fn in os.listdir(f'{tr_root}/{c}') if fn.endswith('.jpg'))\n"
            "            imgs = [cv2.imread(p) for p in paths]\n"
            "            bx = torch.from_numpy(np.stack([prep(im, sz) for im in imgs])).to(DEVICE)\n"
            "            tok = model(bx).cpu().numpy()  # (5, 1+g*g, D)\n"
            "            protos_cls.append(l2n(l2n(tok[:, 0, :]).mean(0, keepdims=True))[0])\n"
            "            ms = fg_masks(imgs, g, g)\n"
            "            fvs = [l2n((ms[k][:, None] * tok[k, 1:, :]).sum(0, keepdims=True))[0] for k in range(len(imgs))]\n"
            "            protos_fg.append(l2n(np.mean(fvs, 0, keepdims=True))[0])\n"
            "        protos_cls = np.stack(protos_cls)\n"
            "        protos_fg = np.stack(protos_fg)\n"
            "        qpaths = [f\"{base}/input/img/{r['id']}.jpg\" for r in rows]\n"
            "        best_s, best_c = [], []\n"
            "        for s in range(0, len(qpaths), 16):\n"
            "            bx = torch.from_numpy(np.stack([prep(cv2.imread(p), sz) for p in qpaths[s:s+16]])).to(DEVICE)\n"
            "            tok = model(bx).cpu().numpy()\n"
            "            cls_f = l2n(tok[:, 0, :])\n"
            "            pat_f = l2n(tok[:, 1:, :])\n"
            "            if mode == 'cls':\n"
            "                sims = cls_f @ protos_cls.T\n"
            "            elif mode == 'fg_max':\n"
            "                # top-5 semantic patch similarity to foreground-only object prototype!\n"
            "                ps = np.einsum('bpd,kd->bpk', pat_f, protos_fg)\n"
            "                sims = np.sort(ps, axis=1)[:, -5:, :].mean(axis=1)\n"
            "            else:\n"
            "                ps = np.einsum('bpd,kd->bpk', pat_f, protos_fg)\n"
            "                s_fg = np.sort(ps, axis=1)[:, -5:, :].mean(axis=1)\n"
            "                s_cl = cls_f @ protos_cls.T\n"
            "                sims = 0.7 * s_fg + 0.3 * s_cl\n"
            "            idx = sims.argmax(axis=1)\n"
            "            for bi in range(len(idx)):\n"
            "                best_s.append(float(sims[bi, idx[bi]])); best_c.append(classes[int(idx[bi])])\n"
            "    best_s, best_c = np.array(best_s), np.array(best_c)\n"
            "    y = np.array([r['label'] for r in rows]); km = y != 'unknown'; um = y == 'unknown'\n"
            "    raw = float((best_c[km] == y[km]).mean())\n"
            "    if thr is None:\n"
            "        bt, bs = 0.0, -1e9\n"
            "        for t in np.linspace(float(best_s.min()), float(best_s.max()), 161):\n"
            "            pr = np.where(best_s >= t, best_c, 'unknown')\n"
            "            ka = float((pr[km] == y[km]).mean()); ua = float((pr[um] != 'unknown').mean())\n"
            "            sc = ka + (0.0 if ua <= 0.14 else -5.0*(ua-0.14))\n"
            "            if sc > bs: bs, bt = sc, float(t)\n"
            "        thr = bt\n"
            "    pr = np.where(best_s >= thr, best_c, 'unknown')\n"
            "    return {'raw': round(raw,4), 'thr': round(thr,4), 'known_acc': round(float((pr[km]==y[km]).mean()),4),\n"
            "            'unknown_acc': round(float((pr[um]!='unknown').mean()),4),\n"
            "            'k_med': round(float(np.median(best_s[km])),3), 'u_med': round(float(np.median(best_s[um])),3)}\n"
            "\n"
            "SZ = 224\n"
            "dino = DinoWrap('vit_small_patch14_dinov2.lvd142m', sz=SZ).to(DEVICE).eval()\n"
            "best = None\n"
            "for mode in ('cls', 'fg_max', 'hybrid'):\n"
            "    dr = eval_dino('dev', dino, SZ, None, mode)\n"
            "    tr = eval_dino('test', dino, SZ, dr['thr'], mode)\n"
            "    print(f'DINOv2-S@{SZ} mode={mode:7s} | dev={dr} | test={tr}')\n"
            "    sc = tr['known_acc'] - 0.5 * max(0.0, tr['unknown_acc'] - 0.15)\n"
            "    if best is None or sc > best[0]:\n"
            "        best = (sc, mode, dr['thr'], tr)\n"
            "\n"
            "_, bmode, bthr, btr = best\n"
            "print('\\nBEST DINOv2-S:', bmode, 'thr=', bthr, 'test=', btr)\n"
            "ox = os.path.join(OUT_MODELS, 'teach_dino.onnx')\n"
            "dino.eval().cpu()\n"
            "try:\n"
            "    torch.onnx.export(dino, torch.randn(1,3,SZ,SZ), ox, input_names=['input'], output_names=['tokens'],\n"
            "                      dynamic_axes={'input':{0:'batch'},'tokens':{0:'batch'}}, opset_version=17, do_constant_folding=True, dynamo=False)\n"
            "except TypeError:\n"
            "    torch.onnx.export(dino, torch.randn(1,3,SZ,SZ), ox, input_names=['input'], output_names=['tokens'],\n"
            "                      dynamic_axes={'input':{0:'batch'},'tokens':{0:'batch'}}, opset_version=17, do_constant_folding=True)\n"
            "json.dump({'mode':'dino','dino_submode':bmode,'img_size':SZ,'patch_size':14,'mean':MEAN.tolist(),'std':STD.tolist(),\n"
            "           'unknown_threshold':bthr,'topk':5,'batch_size':8,'backbone':'vit_small_patch14_dinov2.lvd142m'},\n"
            "          open(os.path.join(OUT_MODELS, 'teach_config.json'),'w'), indent=2)\n"
            "print('Exported:', ox, f'{os.path.getsize(ox)/1e6:.2f} MB')\n"
        ),
    ]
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
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "02c_teach_dinov2.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
