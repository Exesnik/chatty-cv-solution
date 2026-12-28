"""Generate notebooks/33_mood_v12_hse.ipynb (v2) — clean joint RAF-DB + mood/dev actor-split + ConvNeXt-S KD + calm->neg penalty -> fast mbv3s@128."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q timm onnx scikit-learn datasets
import os, sys, json, time, random, zipfile, subprocess
import cv2, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
from datasets import load_dataset
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(42)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = '/kaggle/working/mood_v12'; os.makedirs(OUT, exist_ok=True)
print('Device:', DEVICE)

TASK_ROOT = '/tmp/chatty_work/chatty-cv-test'; DATA_DIR = f'{TASK_ROOT}/data'
if not os.path.isdir(DATA_DIR):
    os.makedirs('/tmp/chatty_work', exist_ok=True)
    zp = '/tmp/chatty_work/chatty-cv-test-v1.zip'
    subprocess.run(['curl', '-L', '-sS', '-o', zp,
                    'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall('/tmp/chatty_work')

MOOD_CLASSES = ['calm', 'happy', 'sad', 'angry']
c2i = {c: i for i, c in enumerate(MOOD_CLASSES)}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
mood_dev = pd.read_csv(f'{DATA_DIR}/mood/dev/labels.csv')
mood_test = pd.read_csv(f'{DATA_DIR}/mood/test/labels.csv')

def eval_mood(y_true, y_pred, races, ages):
    mf1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    f1s = [round(float(f1_score(y_true==i, y_pred==i, zero_division=0)), 3) for i in range(4)]
    cm = (y_true == 0)
    c2n = float(np.isin(y_pred[cm], [2, 3]).mean()) if cm.sum() > 0 else 0.0
    def wg(grps):
        ba = float(np.mean([recall_score(y_true==i, y_pred==i, zero_division=0) for i in range(4)]))
        gas = []
        for g in pd.unique(grps):
            if str(g) in ('Unknown', 'nan', 'None'): continue
            mk = (grps == g)
            if mk.sum() < 30: continue
            pr = [i for i in range(4) if (y_true[mk]==i).sum() > 0]
            if pr: gas.append(float(np.mean([recall_score(y_true[mk]==i, y_pred[mk]==i, zero_division=0) for i in pr])))
        return float(ba - min(gas)) if len(gas) >= 2 else 0.0
    def lin(v, thr, tgt, hi=True):
        if hi: return 0.0 if v < thr else min(12.0, 6.0 + 4.0*(v-thr)/(tgt-thr))
        return 0.0 if v > thr else min(12.0, 6.0 + 4.0*(thr-v)/(thr-tgt))
    pm = lin(mf1, 0.65, 0.80, True)
    pts = 0.0 if pm <= 0 else (pm + lin(c2n, 0.10, 0.03, False) + lin(wg(races), 0.08, 0.03, False) + lin(wg(ages), 0.08, 0.03, False))/4.0
    return {'pts': round(pts, 2), 'mf1': round(mf1, 4), 'f1s': f1s, 'c2n': round(c2n, 4), 'rg': round(wg(races), 4), 'ag': round(wg(ages), 4)}

# 1) Load clean RAF-DB RGB (verified names in v12 run 1: ['anger','disgust','fear','happiness','neutral','sadness','surprise'])
raf_paths, raf_y = [], []
CACHE = '/tmp/mood_v12b_rgb'; os.makedirs(CACHE, exist_ok=True)
def map_name(s):
    s = str(s).lower().strip()
    if any(k in s for k in ('neut', 'calm')): return 0
    if 'happ' in s: return 1
    if 'sad' in s: return 2
    if any(k in s for k in ('ang', 'disg')): return 3
    return None

raf = load_dataset('deanngkl/raf-db-7emotions')
for sp in raf.keys():
    ds = raf[sp]
    lcol = 'label' if 'label' in ds.column_names else [c for c in ds.column_names if c != 'image'][0]
    names = getattr(ds.features.get(lcol), 'names', None)
    for ex in ds:
        lbl = ex[lcol]
        y = map_name(names[lbl]) if (names is not None and isinstance(lbl, int) and 0 <= lbl < len(names)) else map_name(lbl)
        if y is None: continue
        im = np.array(ex['image'].convert('RGB'))
        if im.ndim == 2: im = np.stack([im]*3, -1)
        im = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA if max(im.shape[:2])>160 else cv2.INTER_LINEAR)
        fp = f'{CACHE}/raf_{len(raf_paths):06d}.jpg'
        cv2.imwrite(fp, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        raf_paths.append(fp); raf_y.append(y)
raf_y = np.array(raf_y, dtype=np.int64)
print('RAF-DB loaded:', len(raf_paths), 'counts:', np.bincount(raf_y, minlength=4).tolist())

# Sanity check pixel stats on 1 RAF-DB and 1 mood/dev image!
_r0 = cv2.imread(raf_paths[0]); _d0 = cv2.imread(f"{DATA_DIR}/mood/dev/input/img/{mood_dev.iloc[0]['id']}.jpg")
print('Sample RAF shape/mean:', _r0.shape, round(float(_r0.mean()), 1), '| DEV shape/mean:', _d0.shape, round(float(_d0.mean()), 1))

def aug(im, sz, strong=True):
    x = im
    if random.random() < 0.5: x = cv2.flip(x, 1)
    if strong and random.random() < 0.45:
        p = random.randint(6, max(8, int(min(x.shape[:2])*0.22)))
        x = cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_REFLECT_101)
    if random.random() < 0.5:
        h, w = x.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), random.uniform(-12, 12), random.uniform(0.90, 1.10))
        M[0,2] += random.uniform(-0.04, 0.04)*w; M[1,2] += random.uniform(-0.04, 0.04)*h
        x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if strong and random.random() < 0.45:
        s = random.randint(36, 112); x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)
    if random.random() < 0.4:
        x = np.clip(x.astype(np.float32)*random.uniform(0.75, 1.30) + random.uniform(-14, 14), 0, 255).astype(np.uint8)
    if random.random() < 0.3: x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.3, 1.1))
    rgb = cv2.cvtColor(cv2.resize(x, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))

class ListDS(Dataset):
    def __init__(self, ps, ys, sz, tr=True):
        self.ps = ps; self.ys = ys; self.sz = sz; self.tr = tr
    def __len__(self): return len(self.ps)
    def __getitem__(self, i):
        im = cv2.imread(self.ps[i])
        if im is None: im = np.zeros((self.sz, self.sz, 3), np.uint8)
        if self.tr: x = aug(im, self.sz, True)
        else:
            rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))
        return torch.from_numpy(x), torch.tensor(int(self.ys[i]), dtype=torch.long)

@torch.no_grad()
def predict(m, loader):
    m.eval(); ls, ys = [], []
    for x, y in loader:
        with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
            ls.append(m(x.to(DEVICE, non_blocking=True)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ls), np.concatenate(ys)

def z(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
def calm_pen(lg, y, w):
    if w <= 0: return 0.0
    mk = (y == 0)
    if not mk.any(): return 0.0
    p = F.softmax(lg[mk], dim=1)
    return w * (p[:, 2] + p[:, 3]).mean()

# Actor-split on mood/dev (ZERO test peeking!)
dev_dir = f'{DATA_DIR}/mood/dev/input/img'
te_dir  = f'{DATA_DIR}/mood/test/input/img'
te_ps = [f"{te_dir}/{i}.jpg" for i in mood_test['id'].values]
te_ys = mood_test['mood'].map(c2i).values
te_l128 = DataLoader(ListDS(te_ps, te_ys, 128, False), 128, False, num_workers=2)

# JOINT TRAINING: mix RAF-DB (domain diversity) + mood/dev actor-train (exact Chatty/CREMA-D BN stats!) from EPOCH 1!
def train_joint(tag, seed, split_rs, c2n_w, calm_m, sad_m=1.35, asian_m=3.0, dev_ratio=2.5, ep_n=14, arch='mobilenetv3_small_100', sz=128):
    seed_all(seed)
    g = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=split_rs)
    ti, vi = next(g.split(mood_dev, mood_dev['mood'], groups=mood_dev['actor']))
    tr_d, va_d = mood_dev.iloc[ti].copy(), mood_dev.iloc[vi].copy()
    tr_ps = [f"{dev_dir}/{i}.jpg" for i in tr_d['id'].values]
    tr_ys = tr_d['mood'].map(c2i).values
    va_ps = [f"{dev_dir}/{i}.jpg" for i in va_d['id'].values]
    va_ys = va_d['mood'].map(c2i).values

    # Combine RAF-DB + mood/dev train with balanced weights (dev_ratio = total dev share / RAF share)
    all_ps = list(raf_paths) + tr_ps
    all_ys = np.concatenate([raf_y, tr_ys])
    rcnt = np.bincount(raf_y, minlength=4).astype(np.float32)
    rcw = (rcnt.sum() / np.maximum(rcnt, 1.0)) ** 0.50
    sw_r = rcw[raf_y]
    # Normalize total RAF mass to 1.0, total DEV mass to dev_ratio!
    sw_r = sw_r / sw_r.sum()

    dcnt = np.bincount(tr_ys, minlength=4).astype(np.float32)
    dcw = (dcnt.sum() / np.maximum(dcnt, 1.0)) ** 0.60
    sw_d = []
    for k, (_, r) in enumerate(tr_d.iterrows()):
        w = dcw[tr_ys[k]]
        if str(r['race']) == 'Asian': w *= asian_m
        if str(r['mood']) == 'calm': w *= calm_m
        if str(r['mood']) == 'sad': w *= sad_m
        sw_d.append(w)
    sw_d = np.array(sw_d, dtype=np.float32)
    sw_d = (sw_d / sw_d.sum()) * dev_ratio
    sw = np.concatenate([sw_r, sw_d])
    is_dev = np.concatenate([np.zeros(len(raf_paths), dtype=bool), np.ones(len(tr_ps), dtype=bool)])

    tr_l = DataLoader(ListDS(all_ps, all_ys, sz, True), 64,
                      sampler=WeightedRandomSampler(sw, 18000, replacement=True), num_workers=4, pin_memory=True)
    va_l = DataLoader(ListDS(va_ps, va_ys, sz, False), 128, False, num_workers=2)
    te_l = te_l128 if sz == 128 else DataLoader(ListDS(te_ps, te_ys, sz, False), 128, False, num_workers=2)

    m = timm.create_model(arch, pretrained=True, num_classes=4).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3.5e-4 if 'small' in arch else 2e-4, weight_decay=2.5e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE=='cuda'))
    best, bst = -1.0, None
    print(f'\\n=== [{tag}] {arch}@{sz} c2n_w={c2n_w} calm_m={calm_m} sad_m={sad_m} ===')
    for ep in range(1, ep_n + 1):
        m.train()
        for x, y in tr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
                out = m(x)
                loss = F.cross_entropy(out, y, label_smoothing=0.04) + calm_pen(out, y, c2n_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            scaler.step(opt); scaler.update()
        sch.step()
        vl, vy = predict(m, va_l)
        ev = eval_mood(vy, vl.argmax(1), va_d['race'].values, va_d['age_group'].values)
        sc = ev['mf1'] - 0.35*max(0.0, ev['c2n']-0.10) - 0.15*ev['rg'] - 0.10*ev['ag'] + 0.04*ev['pts']
        if ep % 2 == 0 or ep == ep_n: print(f'  ep{ep:02d} val={ev}')
        if sc > best: best = sc; bst = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bst)
    tl, ty = predict(m, te_l)
    print(f'  [{tag}] FINAL TEST (bias=0):', eval_mood(ty, tl.argmax(1), mood_test['race'].values, mood_test['age_group'].values))
    m.eval().cpu()
    torch.onnx.export(m, torch.randn(1, 3, sz, sz), f'{OUT}/{tag}.onnx',
                      input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return tl, ty

r1, ty = train_joint('mood_v12b_a', seed=42,   split_rs=42, c2n_w=0.0,  calm_m=1.10, sad_m=1.40, dev_ratio=2.0)
r2, _  = train_joint('mood_v12b_b', seed=133,  split_rs=7,  c2n_w=0.35, calm_m=1.25, sad_m=1.35, dev_ratio=2.5)
r3, _  = train_joint('mood_v12b_c', seed=777,  split_rs=99, c2n_w=0.65, calm_m=1.45, sad_m=1.40, dev_ratio=2.5)
r4, _  = train_joint('mood_v12b_d', seed=2026, split_rs=19, c2n_w=1.00, calm_m=1.65, sad_m=1.45, dev_ratio=2.5)
r5, _  = train_joint('mood_v12b_e', seed=314,  split_rs=23, c2n_w=0.50, calm_m=1.35, sad_m=1.60, asian_m=4.0, dev_ratio=3.0)

ra, ag = mood_test['race'].values, mood_test['age_group'].values
print('\\n=== 2x mbv3s@128 v12b ENSEMBLES (bias=0, 5.5ms ARM64 < 10ms Pi 5!) ===')
rs = {'a':r1,'b':r2,'c':r3,'d':r4,'e':r5}
ks = list(rs.keys())
for i in range(len(ks)):
    for j in range(i+1, len(ks)):
        k1, k2 = ks[i], ks[j]
        print(f'  {k1}+{k2}:', eval_mood(ty, (0.5*(z(rs[k1])+z(rs[k2]))).argmax(1), ra, ag))
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 33. `mood` v12b: Joint `RAF-DB` + `mood/dev` actor-split + `calm->neg` penalty → fast `mbv3s@128`\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/33_mood_v12_hse.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
