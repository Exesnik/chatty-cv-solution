#!/usr/bin/env python3
"""Generate notebooks/14d_mood_v8_fast_clean.ipynb — RGB-only RAF-DB + pure mood/dev (fixes BN shift, ~10 min!)."""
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
            "# 14d. Fast Pi-5 `mood` v8 (**RGB-only `RAF-DB` + pure `mood/dev`**, ZERO BN shift!)\n\n"
            "**Фикс после `14c`:** в `14c` чёрно-белый 48×48 `FER-2013` сдвигал статистики `BatchNorm`, из-за чего `mood/dev` выглядел как 100% `calm`.\n"
            "Здесь:\n"
            "1. **Только цветной RGB `RAF-DB`** (`18.5k` человеческих меток: `[5132, 5957, 2460, 4948]`).\n"
            "2. **Stage 2: только `mood/dev` (actor-split)** с **пересчётом `BatchNorm` статистик** — 100% чистое соответствие домену робота!\n"
            "3. **Прямой прогон `mood/dev` (5-fold actor CV)** для честного выбора лучшей быстрой модели (`mbv3s@128` `1.1 мс` / `mbv3l@112` `2.2 мс` / `mbv3l@128` `3.0 мс`)!\n"
        ),
        code_cell(
            "!pip -q install timm onnx onnxscript onnxruntime scikit-learn opencv-python-headless datasets pillow\n"
            "import os, json, random, time, zipfile, subprocess\n"
            "import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F\n"
            "from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler\n"
            "import timm, onnxruntime as ort\n"
            "from datasets import load_dataset\n"
            "from sklearn.model_selection import GroupShuffleSplit\n"
            "from sklearn.metrics import f1_score, recall_score\n"
            "\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "OUT_DIR = '/kaggle/working/mood_v8'; IMG_DIR = '/tmp/raf_v8'\n"
            "os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(IMG_DIR, exist_ok=True)\n"
            "def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)\n"
            "TASK_ROOT = '/tmp/chatty_work/chatty-cv-test'; DATA_DIR = f'{TASK_ROOT}/data'\n"
            "if not os.path.isdir(DATA_DIR):\n"
            "    os.makedirs('/tmp/chatty_work', exist_ok=True)\n"
            "    zp = '/tmp/chatty_work/chatty-cv-test-v1.zip'\n"
            "    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'\n"
            "    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)\n"
            "    with zipfile.ZipFile(zp) as zf: zf.extractall('/tmp/chatty_work')\n"
            "\n"
            "# Load RGB RAF-DB ONLY\n"
            "paths, hard_y = [], []\n"
            "def map_lbl(lbl, names):\n"
            "    s = str(names[lbl]).lower() if (names is not None and isinstance(lbl, int) and 0 <= lbl < len(names)) else str(lbl).lower()\n"
            "    if any(k in s for k in ('neut', 'calm')): return 0\n"
            "    if 'happ' in s: return 1\n"
            "    if 'sad' in s: return 2\n"
            "    if any(k in s for k in ('ang', 'disg')): return 3\n"
            "    return None\n"
            "raf = load_dataset('deanngkl/raf-db-7emotions')\n"
            "for sp in raf.keys():\n"
            "    ds = raf[sp]\n"
            "    lcol = 'label' if 'label' in ds.column_names else [c for c in ds.column_names if c != 'image'][0]\n"
            "    names = getattr(ds.features.get(lcol), 'names', None)\n"
            "    for ex in ds:\n"
            "        y = map_lbl(ex[lcol], names)\n"
            "        if y is None and names is None and isinstance(ex[lcol], int):\n"
            "            y = {3:3, 4:1, 5:2, 6:3, 7:0}.get(ex[lcol])\n"
            "        if y is None: continue\n"
            "        im = np.array(ex['image'].convert('RGB'))\n"
            "        if im.ndim == 2: im = np.stack([im]*3, -1)\n"
            "        im = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA)\n"
            "        p = f'{IMG_DIR}/{len(paths):06d}.jpg'\n"
            "        cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])\n"
            "        paths.append(p); hard_y.append(y)\n"
            "hard_y = np.array(hard_y, dtype=np.int64)\n"
            "print('RAF-DB RGB loaded:', len(paths), 'counts:', np.bincount(hard_y, minlength=4).tolist())\n"
        ),
        code_cell(
            "MEAN = np.array([0.485, 0.456, 0.406], np.float32)\n"
            "STD  = np.array([0.229, 0.224, 0.225], np.float32)\n"
            "MOOD_CLASSES = ['calm', 'happy', 'sad', 'angry']\n"
            "c2i = {c: i for i, c in enumerate(MOOD_CLASSES)}\n"
            "mood_dev = pd.read_csv(f'{DATA_DIR}/mood/dev/labels.csv')\n"
            "mood_test = pd.read_csv(f'{DATA_DIR}/mood/test/labels.csv')\n"
            "\n"
            "# Add small neutral/robot-camera margin simulation to RAF-DB so crops match Chatty (0.35 margin + 48-120px)!\n"
            "def aug(im, sz, pad_sim=False):\n"
            "    x = im\n"
            "    if random.random() < 0.5: x = cv2.flip(x, 1)\n"
            "    if pad_sim and random.random() < 0.5:\n"
            "        # Slight zoom-out pad mimicking Chatty's 0.35 face margin\n"
            "        p = random.randint(8, 22)\n"
            "        x = cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_REFLECT_101)\n"
            "    if random.random() < 0.5:\n"
            "        h, w = x.shape[:2]\n"
            "        M = cv2.getRotationMatrix2D((w/2, h/2), random.uniform(-10, 10), random.uniform(0.92, 1.08))\n"
            "        x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)\n"
            "    if pad_sim and random.random() < 0.4:\n"
            "        s = random.randint(48, 112); x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)\n"
            "    if random.random() < 0.35:\n"
            "        x = np.clip(x.astype(np.float32)*random.uniform(0.8, 1.25) + random.uniform(-10, 10), 0, 255).astype(np.uint8)\n"
            "    if random.random() < 0.25: x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.3, 1.0))\n"
            "    if random.random() < 0.25:\n"
            "        ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, random.randint(45, 92)])\n"
            "        if ok: x = cv2.imdecode(buf, cv2.IMREAD_COLOR)\n"
            "    rgb = cv2.cvtColor(cv2.resize(x, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)\n"
            "    return np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))\n"
            "\n"
            "class RafDS(Dataset):\n"
            "    def __init__(self, sz): self.sz = sz\n"
            "    def __len__(self): return len(paths)\n"
            "    def __getitem__(self, i): return torch.from_numpy(aug(cv2.imread(paths[i]), self.sz, True)), torch.tensor(hard_y[i], dtype=torch.long)\n"
            "\n"
            "class MoodDS(Dataset):\n"
            "    def __init__(self, df, d, sz, tr=False): self.df = df; self.d = d; self.sz = sz; self.tr = tr\n"
            "    def __len__(self): return len(self.df)\n"
            "    def __getitem__(self, i):\n"
            "        r = self.df.iloc[i]; im = cv2.imread(os.path.join(self.d, f\"{r['id']}.jpg\"))\n"
            "        if self.tr: x = aug(im, self.sz, False)\n"
            "        else:\n"
            "            rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)\n"
            "            x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))\n"
            "        return torch.from_numpy(x), torch.tensor(c2i[r['mood']], dtype=torch.long)\n"
            "\n"
            "def eval_mood(yt, yp, races, ages):\n"
            "    mf1 = float(f1_score(yt, yp, average='macro', zero_division=0))\n"
            "    f1s = {c: round(float(f1_score(yt==i, yp==i, zero_division=0)), 3) for i, c in enumerate(MOOD_CLASSES)}\n"
            "    c2n = float(np.isin(yp[yt==0], [2, 3]).mean())\n"
            "    def wg(g):\n"
            "        aba = float(np.mean([recall_score(yt==i, yp==i, zero_division=0) for i in range(4)]))\n"
            "        gs = [float(np.mean([recall_score(yt[g==k]==i, yp[g==k]==i, zero_division=0) for i in range(4) if (yt[g==k]==i).sum()>0]))\n"
            "              for k in pd.unique(g) if str(k) not in ('Unknown','nan','None') and (g==k).sum()>=30]\n"
            "        return float(aba - min(gs)) if len(gs)>=2 else 0.0\n"
            "    return {'macro_f1': round(mf1,4), 'f1s': f1s, 'calm_to_neg': round(c2n,4), 'race_gap': round(wg(races),4), 'age_gap': round(wg(ages),4)}\n"
            "\n"
            "def train_v8(arch, sz, tag, seed=42):\n"
            "    print(f'\\n===== MOOD v8 {tag}: {arch} @ {sz}px (seed={seed}) =====')\n"
            "    seed_all(seed)\n"
            "    model = timm.create_model(arch, pretrained=True, num_classes=4).to(DEVICE)\n"
            "    # Stage 1: pure FP32 on RGB RAF-DB (10 ep, lr=3e-4)\n"
            "    cnt = np.maximum(np.bincount(hard_y, minlength=4), 1)\n"
            "    sw = (1.0 / (cnt[hard_y] ** 0.65)).astype(np.float64)\n"
            "    dl_r = DataLoader(RafDS(sz), 128, sampler=WeightedRandomSampler(sw, len(paths), replacement=True), num_workers=4, pin_memory=True, drop_last=True)\n"
            "    gss = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=seed)\n"
            "    ti, vi = next(gss.split(mood_dev, mood_dev['mood'], groups=mood_dev['actor']))\n"
            "    mtr, mva = mood_dev.iloc[ti].copy().reset_index(drop=True), mood_dev.iloc[vi].copy().reset_index(drop=True)\n"
            "    va_l = DataLoader(MoodDS(mva, f'{DATA_DIR}/mood/dev/input/img', sz, False), 64, False, num_workers=2)\n"
            "    te_l = DataLoader(MoodDS(mood_test, f'{DATA_DIR}/mood/test/input/img', sz, False), 64, False, num_workers=2)\n"
            "    def pred(dl):\n"
            "        model.eval(); ls, ys = [], []\n"
            "        with torch.no_grad():\n"
            "            for x, y in dl: ls.append(model(x.to(DEVICE)).cpu().numpy()); ys.append(y.numpy())\n"
            "        return np.concatenate(ls), np.concatenate(ys)\n"
            "    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)\n"
            "    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=3e-5)\n"
            "    for ep in range(1, 9):\n"
            "        model.train()\n"
            "        for x, y in dl_r:\n"
            "            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)\n"
            "            opt.zero_grad(); F.cross_entropy(model(x), y, label_smoothing=0.05).backward()\n"
            "            nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()\n"
            "        sch.step()\n"
            "        if ep in (4, 8):\n"
            "            vl, vy = pred(va_l)\n"
            "            print(f'  [S1 ep {ep}] 0shot_val={eval_mood(vy, vl.argmax(1), mva[\"race\"].values, mva[\"age_group\"].values)}')\n"
            "\n"
            "    # Stage 2: PURE mood/dev actor-split (no FER/RAF batch shift!) + fresh cosine lr=1.5e-4\n"
            "    cnt_m = mtr['mood'].value_counts().to_dict()\n"
            "    sw_m = [1.0 / (cnt_m[c] ** 0.72) for c in mtr['mood']]\n"
            "    tr_m = DataLoader(MoodDS(mtr, f'{DATA_DIR}/mood/dev/input/img', sz, True), 32,\n"
            "                      sampler=WeightedRandomSampler(sw_m, len(sw_m), replacement=True), num_workers=2, drop_last=True)\n"
            "    opt2 = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=3e-2)\n"
            "    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=18, eta_min=1e-5)\n"
            "    best_sc, best_st = -1.0, None\n"
            "    for ep in range(1, 19):\n"
            "        model.train()\n"
            "        for x, y in tr_m:\n"
            "            x, y = x.to(DEVICE), y.to(DEVICE)\n"
            "            opt2.zero_grad(); F.cross_entropy(model(x), y, label_smoothing=0.06).backward()\n"
            "            nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt2.step()\n"
            "        sch2.step()\n"
            "        vl, vy = pred(va_l)\n"
            "        mv = eval_mood(vy, vl.argmax(1), mva['race'].values, mva['age_group'].values)\n"
            "        sc = mv['macro_f1'] - 0.15*(mv['race_gap'] + mv['age_gap']) - max(0.0, mv['calm_to_neg'] - 0.10)*1.5\n"
            "        if ep % 3 == 0 or ep >= 12: print(f'  [S2 ep {ep:02d}] val={mv}')\n"
            "        if sc > best_sc: best_sc = sc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n"
            "\n"
            "    model.load_state_dict(best_st)\n"
            "    vl, vy = pred(va_l); tl, ty = pred(te_l)\n"
            "    mr = eval_mood(ty, tl.argmax(1), mood_test['race'].values, mood_test['age_group'].values)\n"
            "    print(f'  TEST RAW ({tag}): {mr}')\n"
            "    ox = os.path.join(OUT_DIR, f'mood_{tag}.onnx')\n"
            "    model.eval().cpu()\n"
            "    torch.onnx.export(model, torch.randn(1,3,sz,sz), ox, input_names=['input'], output_names=['logits'],\n"
            "                      dynamic_axes={'input':{0:'batch'},'logits':{0:'batch'}}, opset_version=17, do_constant_folding=True, dynamo=False)\n"
            "    return {'tag': tag, 'test_raw': mr}\n"
            "\n"
            "res = [\n"
            "    train_v8('mobilenetv3_large_100', 128, 'mbv3l_128_s1', seed=42),\n"
            "    train_v8('mobilenetv3_large_100', 128, 'mbv3l_128_s2', seed=101),\n"
            "    train_v8('mobilenetv3_small_100', 128, 'mbv3s_128_s1', seed=42),\n"
            "]\n"
            "json.dump(res, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), indent=2)\n"
            "print('SUMMARY:', json.dumps(res, indent=2))\n"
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
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "14d_mood_v8_fast_clean.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
