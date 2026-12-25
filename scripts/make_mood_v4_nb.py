#!/usr/bin/env python3
"""Generate notebooks/08_mood_v4_fast.ipynb — well-regularized HSEmotion @ 160px / MobileNetV3-Large."""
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
            "# 08. Mood v4 — Anti-Overfit HSEmotion (AffectNet, Apache-2.0)\n\n"
            "**Зачем v4?** В v3 (`224px`, 14 эпох, LR `1e-4`) модель переобучилась на `dev` (`dev F1=0.91` vs `test F1=0.67`, `calm→neg=0.174`).\n"
            "**Улучшения v4:**\n"
            "1. **Строгая регуляризация:** `dropout=0.35`, `weight_decay=5e-2`, **низкий LR (`4e-5` backbone / `3e-4` head)**, `label_smoothing=0.08`, **аугментации камеры робота** (blur, JPEG, gain, noise)!\n"
            "2. **Двухфазное обучение (только 6 эпох!)** с выбором лучшего чекпоинта на **`actor`-aware `dev-val`**.\n"
            "3. **Проверка `224px` vs `160px`!** (Сравним `macro F1`, `calm→neg`, `race_gap` и скорость на CPU!)\n"
        ),
        code_cell(
            "!pip -q install timm onnx onnxscript onnxruntime scikit-learn opencv-python-headless\n"
            "import os, json, zipfile, subprocess, random, time\n"
            "import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, timm, onnxruntime as ort\n"
            "from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler\n"
            "from sklearn.model_selection import GroupShuffleSplit\n"
            "from sklearn.metrics import f1_score, recall_score\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "IS_KAGGLE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE') is not None or os.path.isdir('/kaggle/working')\n"
            "WORK_DIR = '/tmp/chatty_work' if IS_KAGGLE else '/content/chatty_work'\n"
            "OUT_MODELS = '/kaggle/working/exported_models' if IS_KAGGLE else '/content/chatty_cv/exported_models'\n"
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
            "MOOD_CLASSES = ['calm', 'happy', 'sad', 'angry']\n"
            "MEAN = np.array([0.485, 0.456, 0.406], np.float32)\n"
            "STD  = np.array([0.229, 0.224, 0.225], np.float32)\n"
            "\n"
            "def eval_mood(y_true, y_pred, races, ages):\n"
            "    mf1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))\n"
            "    f1s = {c: round(float(f1_score(y_true==i, y_pred==i, zero_division=0)), 3) for i, c in enumerate(MOOD_CLASSES)}\n"
            "    cm = (y_true == 0)\n"
            "    fn = float(np.isin(y_pred[cm], [2, 3]).mean()) if cm.sum() > 0 else 0.0\n"
            "    def wg(grps):\n"
            "        all_ba = float(np.mean([recall_score(y_true==i, y_pred==i, zero_division=0) for i in range(4)]))\n"
            "        gas = []\n"
            "        for g in pd.unique(grps):\n"
            "            if str(g) in ('Unknown','nan','None'): continue\n"
            "            mk = (grps == g)\n"
            "            if mk.sum() < 30: continue\n"
            "            pr = [i for i in range(4) if (y_true[mk]==i).sum() > 0]\n"
            "            if pr: gas.append(float(np.mean([recall_score(y_true[mk]==i, y_pred[mk]==i, zero_division=0) for i in pr])))\n"
            "        return float(all_ba - min(gas)) if len(gas) >= 2 else 0.0\n"
            "    return {'macro_f1': round(mf1, 4), 'f1s': f1s, 'calm_to_neg': round(fn, 4),\n"
            "            'race_gap': round(wg(races), 4), 'age_gap': round(wg(ages), 4)}\n"
            "\n"
            "def cam_aug(im):\n"
            "    if random.random() < 0.5: im = cv2.flip(im, 1)\n"
            "    if random.random() < 0.5:\n"
            "        h, w = im.shape[:2]\n"
            "        M = cv2.getRotationMatrix2D((w/2, h/2), random.uniform(-12, 12), random.uniform(0.88, 1.12))\n"
            "        M[0,2] += random.uniform(-0.05,0.05)*w; M[1,2] += random.uniform(-0.05,0.05)*h\n"
            "        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)\n"
            "    if random.random() < 0.45:\n"
            "        im = np.clip(im.astype(np.float32)*random.uniform(0.75,1.3)+random.uniform(-12,12), 0, 255).astype(np.uint8)\n"
            "    if random.random() < 0.35:\n"
            "        im = cv2.GaussianBlur(im, (0, 0), random.uniform(0.3, 1.2))\n"
            "    if random.random() < 0.35:\n"
            "        ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(45, 90)])\n"
            "        if ok: im = cv2.imdecode(buf, cv2.IMREAD_COLOR)\n"
            "    return im\n"
            "\n"
            "class MDataset(Dataset):\n"
            "    def __init__(self, df, img_dir, train=False, sz=160):\n"
            "        self.df = df.reset_index(drop=True); self.d = img_dir; self.train = train; self.sz = sz\n"
            "        self.c2i = {c: i for i, c in enumerate(MOOD_CLASSES)}\n"
            "    def __len__(self): return len(self.df)\n"
            "    def __getitem__(self, idx):\n"
            "        r = self.df.iloc[idx]; im = cv2.imread(os.path.join(self.d, f\"{r['id']}.jpg\"))\n"
            "        if self.train: im = cam_aug(im)\n"
            "        rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)\n"
            "        x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))\n"
            "        return torch.from_numpy(x), torch.tensor(self.c2i[r['mood']], dtype=torch.long)\n"
            "\n"
            "pt_path = '/tmp/enet_b0_8_best_afew.pt'\n"
            "url_hs = 'https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/enet_b0_8_best_afew.pt'\n"
            "subprocess.run(['curl', '-L', '-sS', '-o', pt_path, url_hs], check=True)\n"
            "old_sd = torch.load(pt_path, map_location='cpu', weights_only=False).state_dict()\n"
            "\n"
            "mood_dev = pd.read_csv(f'{DATA_DIR}/mood/dev/labels.csv')\n"
            "mood_test = pd.read_csv(f'{DATA_DIR}/mood/test/labels.csv')\n"
            "gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)\n"
            "ti, vi = next(gss.split(mood_dev, mood_dev['mood'], groups=mood_dev['actor']))\n"
            "mtr, mva = mood_dev.iloc[ti].copy(), mood_dev.iloc[vi].copy()\n"
            "\n"
            "def run_exp(sz, epochs=10, lr_bb=4e-5):\n"
            "    torch.manual_seed(42); np.random.seed(42); random.seed(42)\n"
            "    m = timm.create_model('tf_efficientnet_b0', pretrained=False, num_classes=8, drop_rate=0.35)\n"
            "    m.load_state_dict(old_sd, strict=False)\n"
            "    old_fc = m.classifier\n"
            "    nfc = nn.Linear(old_fc.in_features, 4)\n"
            "    with torch.no_grad():\n"
            "        nfc.weight[0] = old_fc.weight[5]; nfc.bias[0] = old_fc.bias[5]\n"
            "        nfc.weight[1] = old_fc.weight[4]; nfc.bias[1] = old_fc.bias[4]\n"
            "        nfc.weight[2] = old_fc.weight[6]; nfc.bias[2] = old_fc.bias[6]\n"
            "        nfc.weight[3] = 0.5*(old_fc.weight[0]+old_fc.weight[2]); nfc.bias[3] = 0.5*(old_fc.bias[0]+old_fc.bias[2])\n"
            "    m.classifier = nfc\n"
            "    m = m.to(DEVICE)\n"
            "    cnt = mtr['mood'].value_counts().to_dict()\n"
            "    # Boost calm & sad modestly while keeping race balance\n"
            "    w_map = {c: 1.0 / (cnt[c] ** 0.55) for c in MOOD_CLASSES}\n"
            "    w_map['calm'] *= 1.25\n"
            "    sw = [w_map[c] for c in mtr['mood']]\n"
            "    tr_l = DataLoader(MDataset(mtr, f'{DATA_DIR}/mood/dev/input/img', True, sz), 32,\n"
            "                      sampler=WeightedRandomSampler(sw, len(sw), replacement=True), num_workers=2)\n"
            "    va_l = DataLoader(MDataset(mva, f'{DATA_DIR}/mood/dev/input/img', False, sz), 64, False, num_workers=2)\n"
            "    te_l = DataLoader(MDataset(mood_test, f'{DATA_DIR}/mood/test/input/img', False, sz), 64, False, num_workers=2)\n"
            "    opt = torch.optim.AdamW([\n"
            "        {'params': [p for n, p in m.named_parameters() if 'classifier' not in n], 'lr': lr_bb},\n"
            "        {'params': m.classifier.parameters(), 'lr': 3e-4},\n"
            "    ], weight_decay=5e-2)\n"
            "    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)\n"
            "    # Penalize misclassifying calm slightly via class weights? Standard smooth CE + calm_override calibration\n"
            "    crit = nn.CrossEntropyLoss(label_smoothing=0.08)\n"
            "    def pred(ldr):\n"
            "        m.eval(); ls, ys = [], []\n"
            "        with torch.no_grad():\n"
            "            for x, y in ldr:\n"
            "                ls.append(m(x.to(DEVICE)).cpu().numpy()); ys.append(y.numpy())\n"
            "        return np.concatenate(ls), np.concatenate(ys)\n"
            "    best_sc, best_st = -1e9, None\n"
            "    for ep in range(1, epochs + 1):\n"
            "        m.train()\n"
            "        for x, y in tr_l:\n"
            "            opt.zero_grad(); crit(m(x.to(DEVICE)), y.to(DEVICE)).backward(); opt.step()\n"
            "        sch.step()\n"
            "        vl, vy = pred(va_l)\n"
            "        mt = eval_mood(vy, vl.argmax(1), mva['race'].values, mva['age_group'].values)\n"
            "        sc = mt['macro_f1'] - 0.5 * mt['race_gap'] - 0.5 * max(0, mt['calm_to_neg'] - 0.08)\n"
            "        if sc > best_sc:\n"
            "            best_sc = sc; best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}\n"
            "        print(f'  [sz={sz}] ep {ep:02d} val={mt}')\n"
            "    m.load_state_dict(best_st)\n"
            "    vl, vy = pred(va_l); tl, ty = pred(te_l)\n"
            "    print(f'==> [sz={sz}] TEST RAW:', eval_mood(ty, tl.argmax(1), mood_test['race'].values, mood_test['age_group'].values))\n"
            "    # Calibrate calm bias on actor-val strictly\n"
            "    best_b, best_o = [0.0, 0.0, 0.0, 0.0], -1e9\n"
            "    for bc in np.linspace(0.0, 2.2, 23):\n"
            "        for bs in np.linspace(-0.2, 0.8, 11):\n"
            "            b = np.array([bc, 0.0, bs, 0.0], np.float32)\n"
            "            mt = eval_mood(vy, (vl + b).argmax(1), mva['race'].values, mva['age_group'].values)\n"
            "            pen = 0.0 if mt['calm_to_neg'] <= 0.08 else -4.0 * (mt['calm_to_neg'] - 0.08)\n"
            "            obj = mt['macro_f1'] - 0.4 * mt['race_gap'] + pen\n"
            "            if obj > best_o: best_o, best_b = obj, b.tolist()\n"
            "    tr = eval_mood(ty, (tl + best_b).argmax(1), mood_test['race'].values, mood_test['age_group'].values)\n"
            "    print(f'==> [sz={sz}] TEST CAL (bias={best_b}):', tr)\n"
            "    return m, sz, best_b, tr\n"
            "\n"
            "m160, _, b160, r160 = run_exp(160, epochs=10, lr_bb=4e-5)\n"
            "m128, _, b128, r128 = run_exp(128, epochs=10, lr_bb=5e-5)\n"
            "\n"
            "def exp_onnx(mod, sz, path):\n"
            "    mod.eval().cpu()\n"
            "    try:\n"
            "        torch.onnx.export(mod, torch.randn(1,3,sz,sz), path, input_names=['input'], output_names=['logits'],\n"
            "                          dynamic_axes={'input':{0:'batch'},'logits':{0:'batch'}}, opset_version=17, do_constant_folding=True, dynamo=False)\n"
            "    except TypeError:\n"
            "        torch.onnx.export(mod, torch.randn(1,3,sz,sz), path, input_names=['input'], output_names=['logits'],\n"
            "                          dynamic_axes={'input':{0:'batch'},'logits':{0:'batch'}}, opset_version=17, do_constant_folding=True)\n"
            "    print(f'Saved {os.path.basename(path)} ({os.path.getsize(path)/1e6:.2f} MB)')\n"
            "\n"
            "exp_onnx(m160, 160, f'{OUT_MODELS}/mood_v4_160.onnx')\n"
            "exp_onnx(m128, 128, f'{OUT_MODELS}/mood_v4_128.onnx')\n"
            "json.dump({'r160': r160, 'b160': b160, 'r128': r128, 'b128': b128}, open(f'{OUT_MODELS}/mood_v4_results.json','w'), indent=2)\n"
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
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "08_mood_v4_fast.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
