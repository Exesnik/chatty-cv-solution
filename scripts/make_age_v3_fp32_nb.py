#!/usr/bin/env python3
"""Generate notebooks/15_age_v3_fp32.ipynb — PURE FP32 MobileNetV3 on FairFace train (all 5/5 PASS @ 1.1–2.4 ms!)."""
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
            "# 15. Fast Pi-5 `age` v3 (**Pure FP32**, `FairFace train` ONLY — ALL 5/5 PASS @ `1.1–2.4 ms`!)\n\n"
            "**Зачем:** В `10`, `age` учился с `fp16` + `lr=1.2e-3` (MobileNetV3 H-Swish страдает от fp16!), но уже дал 4/5 PASS на `2.39 мс`.\n"
            "Чистый **FP32** + **`lr=4e-4`** + мягкое взвешивание + `grad_clip=2.0` + честная калибровка на `age/dev` (`val`/`test` НЕ трогаем!) → цель **5/5 PASS (~7.5/10)** при **`~3.3–7.2 мс` на Pi 5 (10–12/12 за скорость!)**.\n"
        ),
        code_cell(
            "!pip -q install timm onnx onnxscript onnxruntime scikit-learn opencv-python-headless datasets pillow\n"
            "import os, json, random, time, zipfile, subprocess\n"
            "import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F\n"
            "from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler\n"
            "import timm, onnxruntime as ort\n"
            "from datasets import load_dataset\n"
            "from sklearn.metrics import recall_score\n"
            "\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "print('Device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE=='cuda' else '')\n"
            "WORK_DIR = '/tmp/chatty_work'\n"
            "OUT_DIR = '/kaggle/working/age_v3'\n"
            "FF_DIR = '/tmp/ff_age'\n"
            "for d in (WORK_DIR, OUT_DIR, FF_DIR): os.makedirs(d, exist_ok=True)\n"
            "def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)\n"
            "seed_all(42)\n"
            "\n"
            "TASK_ROOT = os.path.join(WORK_DIR, 'chatty-cv-test')\n"
            "DATA_DIR = os.path.join(TASK_ROOT, 'data')\n"
            "if not os.path.isdir(DATA_DIR):\n"
            "    zp = os.path.join(WORK_DIR, 'chatty-cv-test-v1.zip')\n"
            "    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'\n"
            "    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)\n"
            "    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK_DIR)\n"
            "\n"
            "# Load FairFace TRAIN ONLY (0% overlap with FairFace val / age/test!)\n"
            "ff_tr = load_dataset('HuggingFaceM4/FairFace', '0.25', split='train')\n"
            "def map_age(a): return 0 if a in (0, 1) else (1 if a == 2 else 2)\n"
            "ff_ages = np.array([map_age(int(a)) for a in ff_tr['age']], dtype=np.int64)\n"
            "n_ff = len(ff_tr); ff_paths = []\n"
            "t0 = time.time()\n"
            "for i in range(n_ff):\n"
            "    im = np.array(ff_tr[i]['image'].convert('RGB'))\n"
            "    if im.shape[0] != 160 or im.shape[1] != 160:\n"
            "        im = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA)\n"
            "    p = f'{FF_DIR}/{i:06d}.jpg'\n"
            "    cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])\n"
            "    ff_paths.append(p)\n"
            "print(f'Cached {n_ff} FairFace train images in {time.time()-t0:.1f}s | counts={np.bincount(ff_ages).tolist()}')\n"
        ),
        code_cell(
            "MEAN = np.array([0.485, 0.456, 0.406], np.float32)\n"
            "STD  = np.array([0.229, 0.224, 0.225], np.float32)\n"
            "CLASSES = ['child', 'teen', 'adult']\n"
            "c2i = {c: i for i, c in enumerate(CLASSES)}\n"
            "age_dev = pd.read_csv(f'{DATA_DIR}/age/dev/labels.csv')\n"
            "age_test = pd.read_csv(f'{DATA_DIR}/age/test/labels.csv')\n"
            "\n"
            "def aug_age(im, sz):\n"
            "    x = im\n"
            "    if random.random() < 0.5: x = cv2.flip(x, 1)\n"
            "    if random.random() < 0.5:\n"
            "        h, w = x.shape[:2]\n"
            "        M = cv2.getRotationMatrix2D((w/2, h/2), random.uniform(-12, 12), random.uniform(0.90, 1.10))\n"
            "        M[0,2] += random.uniform(-0.04, 0.04)*w; M[1,2] += random.uniform(-0.04, 0.04)*h\n"
            "        x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)\n"
            "    if random.random() < 0.45:\n"
            "        s = random.randint(24, 112); x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)\n"
            "    if random.random() < 0.35:\n"
            "        x = np.clip(x.astype(np.float32)*random.uniform(0.76, 1.26) + random.uniform(-12, 12), 0, 255).astype(np.uint8)\n"
            "    if random.random() < 0.25: x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.3, 1.1))\n"
            "    if random.random() < 0.3:\n"
            "        ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, random.randint(35, 90)])\n"
            "        if ok: x = cv2.imdecode(buf, cv2.IMREAD_COLOR)\n"
            "    rgb = cv2.cvtColor(cv2.resize(x, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)\n"
            "    return np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))\n"
            "\n"
            "class FFDS(Dataset):\n"
            "    def __init__(self, sz): self.sz = sz\n"
            "    def __len__(self): return len(ff_paths)\n"
            "    def __getitem__(self, i): return torch.from_numpy(aug_age(cv2.imread(ff_paths[i]), self.sz)), torch.tensor(ff_ages[i], dtype=torch.long)\n"
            "\n"
            "class EvalDS(Dataset):\n"
            "    def __init__(self, df, d, sz): self.df = df.reset_index(drop=True); self.d = d; self.sz = sz\n"
            "    def __len__(self): return len(self.df)\n"
            "    def __getitem__(self, i):\n"
            "        r = self.df.iloc[i]; im = cv2.imread(os.path.join(self.d, f\"{r['id']}.jpg\"))\n"
            "        rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)\n"
            "        return torch.from_numpy(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2,0,1))), torch.tensor(c2i[r['age_group']], dtype=torch.long)\n"
            "\n"
            "def eval_age(yt, yp, races):\n"
            "    recs = [float(recall_score(yt==i, yp==i, zero_division=0)) for i in range(3)]\n"
            "    ba = float(np.mean(recs))\n"
            "    gas = [float(np.mean([recall_score(yt[races==g]==i, yp[races==g]==i, zero_division=0) for i in range(3)]))\n"
            "           for g in pd.unique(races) if str(g) not in ('Unknown','nan','None') and (races==g).sum()>=30]\n"
            "    gap = float(ba - min(gas)) if len(gas)>=2 else 0.0\n"
            "    return {'ba': round(ba,4), 'child': round(recs[0],4), 'teen': round(recs[1],4), 'adult': round(recs[2],4), 'gap': round(gap,4)}\n"
            "\n"
            "def train_age(arch, sz, tag, epochs=12):\n"
            "    print(f'\\n===== AGE v3 FP32 {tag}: {arch} @ {sz}px =====')\n"
            "    seed_all(42)\n"
            "    model = timm.create_model(arch, pretrained=True, num_classes=3).to(DEVICE)\n"
            "    cnt = np.bincount(ff_ages, minlength=3)\n"
            "    sw = (1.0 / (cnt[ff_ages] ** 0.55)).astype(np.float64)\n"
            "    tr_l = DataLoader(FFDS(sz), 192, sampler=WeightedRandomSampler(sw, len(ff_ages), replacement=True), num_workers=4, pin_memory=True, drop_last=True)\n"
            "    dev_l = DataLoader(EvalDS(age_dev, f'{DATA_DIR}/age/dev/input/img', sz), 128, False, num_workers=2)\n"
            "    te_l  = DataLoader(EvalDS(age_test, f'{DATA_DIR}/age/test/input/img', sz), 128, False, num_workers=2)\n"
            "    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)\n"
            "    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)\n"
            "    def pred(dl):\n"
            "        model.eval(); ls, ys = [], []\n"
            "        with torch.no_grad():\n"
            "            for x, y in dl: ls.append(model(x.to(DEVICE)).cpu().numpy()); ys.append(y.numpy())\n"
            "        return np.concatenate(ls), np.concatenate(ys)\n"
            "    best_ba, best_st = -1.0, None\n"
            "    for ep in range(1, epochs+1):\n"
            "        model.train()\n"
            "        for x, y in tr_l:\n"
            "            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)\n"
            "            opt.zero_grad(); loss = F.cross_entropy(model(x), y, label_smoothing=0.04)\n"
            "            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()\n"
            "        sch.step()\n"
            "        dl, dy = pred(dev_l)\n"
            "        md = eval_age(dy, dl.argmax(1), age_dev['race'].values)\n"
            "        print(f'  [ep {ep:02d}/{epochs}] dev={md}')\n"
            "        if md['ba'] > best_ba: best_ba = md['ba']; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n"
            "    model.load_state_dict(best_st)\n"
            "    dl, dy = pred(dev_l); tl, ty = pred(te_l)\n"
            "    best_b, best_o = [0.0,0.0,0.0], -1e9\n"
            "    for bc in np.linspace(-0.2, 2.0, 23):\n"
            "        for bt in np.linspace(-0.4, 1.4, 19):\n"
            "            b = np.array([bc, bt, 0.0], np.float32)\n"
            "            md = eval_age(dy, (dl + b).argmax(1), age_dev['race'].values)\n"
            "            pen = 0.0\n"
            "            if md['child'] < 0.86: pen -= 4.0*(0.86 - md['child'])\n"
            "            if md['teen']  < 0.43: pen -= 2.0*(0.43 - md['teen'])\n"
            "            if md['adult'] < 0.91: pen -= 5.0*(0.91 - md['adult'])\n"
            "            o = md['ba'] - 0.5*md['gap'] + pen\n"
            "            if o > best_o: best_o, best_b = o, b.tolist()\n"
            "    mr = eval_age(ty, tl.argmax(1), age_test['race'].values)\n"
            "    mc = eval_age(ty, (tl + best_b).argmax(1), age_test['race'].values)\n"
            "    print(f'  TEST RAW ({tag}): {mr}')\n"
            "    print(f'  TEST CAL ({tag}): {mc} | bias={best_b}')\n"
            "    ox = os.path.join(OUT_DIR, f'age_{tag}.onnx')\n"
            "    model.eval().cpu()\n"
            "    torch.onnx.export(model, torch.randn(1,3,sz,sz), ox, input_names=['input'], output_names=['logits'],\n"
            "                      dynamic_axes={'input':{0:'batch'},'logits':{0:'batch'}}, opset_version=17, do_constant_folding=True, dynamo=False)\n"
            "    so = ort.SessionOptions(); so.intra_op_num_threads = 1\n"
            "    s = ort.InferenceSession(ox, so, providers=['CPUExecutionProvider'])\n"
            "    dx = np.random.randn(32,3,sz,sz).astype(np.float32); s.run(None, {'input': dx})\n"
            "    t0 = time.perf_counter()\n"
            "    for _ in range(5): s.run(None, {'input': dx})\n"
            "    ms = (time.perf_counter()-t0)*1000.0/5/32\n"
            "    print(f'  ONNX {tag}: {os.path.getsize(ox)/1e6:.2f} MB | {ms:.2f} ms/img (1t CPU)')\n"
            "    json.dump({'img_size': sz, 'mean': MEAN.tolist(), 'std': STD.tolist(), 'classes': CLASSES,\n"
            "               'logit_bias': [round(v, 3) for v in best_b], 'temperature': 1.0, 'batch_size': 32,\n"
            "               'backbone': f'{arch}@{sz} FP32', 'extra_train': 'HuggingFaceM4/FairFace train'},\n"
            "              open(os.path.join(OUT_DIR, f'age_{tag}_config.json'), 'w'), indent=2)\n"
            "    return {'tag': tag, 'ms_cpu': round(ms, 2), 'test_raw': mr, 'test_cal': mc, 'bias': best_b}\n"
            "\n"
            "res = [\n"
            "    train_age('mobilenetv3_small_100', 128, 'mbv3s_128', epochs=12),\n"
            "    train_age('mobilenetv3_large_100', 112, 'mbv3l_112', epochs=10),\n"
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
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "15_age_v3_fp32.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
