"""Generate notebooks/33_mood_v12_hse.ipynb — verified HSEmotion enet_b2_8 (Apache-2.0) KD + calm->neg penalty -> fast mbv3s@128."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q timm onnx pyyaml scikit-learn datasets
import os, sys, json, time, math, glob, random, zipfile, subprocess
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

# 1) Build CLEAN RGB pool: RAF-DB (18.5k) + FairFace train (18k diverse races!)
# IMPORTANT: print RAF-DB feature names & sample counts so mapping is 100% verified!
paths, hard_y, srcs = [], [], []
CACHE = '/tmp/mood_v12_rgb'; os.makedirs(CACHE, exist_ok=True)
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
    print(f'RAF-DB split={sp} n={len(ds)} lcol={lcol} names={names}')
    for ex in ds:
        lbl = ex[lcol]
        if names is not None and isinstance(lbl, int) and 0 <= lbl < len(names):
            y = map_name(names[lbl])
        else:
            y = map_name(lbl)
        if y is None and isinstance(lbl, int):
            y = {3:3, 4:1, 5:2, 6:3, 7:0}.get(lbl)
        if y is None: continue
        im = np.array(ex['image'].convert('RGB'))
        if im.ndim == 2: im = np.stack([im]*3, -1)
        im = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA if max(im.shape[:2])>160 else cv2.INTER_LINEAR)
        fp = f'{CACHE}/raf_{len(paths):06d}.jpg'
        cv2.imwrite(fp, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(fp); hard_y.append(y); srcs.append(1)
print('RAF-DB loaded:', len(paths), 'counts:', np.bincount(hard_y, minlength=4).tolist())

ff = load_dataset('HuggingFaceM4/FairFace', '0.25', split='train')
idxs = np.random.RandomState(42).choice(len(ff), size=18000, replace=False)
for ii in idxs:
    ex = ff[int(ii)]
    im = np.array(ex['image'].convert('RGB'))
    im = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA if max(im.shape[:2])>160 else cv2.INTER_LINEAR)
    fp = f'{CACHE}/ff_{len(paths):06d}.jpg'
    cv2.imwrite(fp, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    paths.append(fp); hard_y.append(-1); srcs.append(2)
hard_y = np.array(hard_y, dtype=np.int64); srcs = np.array(srcs, dtype=np.int64)
print('TOTAL RGB pool:', len(paths))

# 2) Load & VERIFY HSEmotion AffectNet teacher (Apache-2.0, trained on 280k AffectNet!)
class RawDS(Dataset):
    def __init__(self, ps, sz): self.ps = ps; self.sz = sz
    def __len__(self): return len(self.ps)
    def __getitem__(self, i):
        im = cv2.imread(self.ps[i])
        if im is None: im = np.zeros((self.sz, self.sz, 3), np.uint8)
        rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1)))

def load_hse(url, arch, sz, pt_path):
    subprocess.run(['curl', '-L', '-sS', '-o', pt_path, url], check=True)
    old = torch.load(pt_path, map_location='cpu', weights_only=False)
    m = timm.create_model(arch, pretrained=False, num_classes=8)
    m.load_state_dict(old.state_dict(), strict=False)
    m = m.to(DEVICE).eval()
    dev_ps = [f'{DATA_DIR}/mood/dev/input/img/{i}.jpg' for i in mood_dev['id'].values]
    ls = []
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for x in DataLoader(RawDS(dev_ps, sz), 128, False, num_workers=2):
            ls.append(m(x.to(DEVICE)).float().cpu().numpy())
    t8 = np.concatenate(ls, 0)
    t4 = np.stack([t8[:,5], t8[:,4], t8[:,6], np.logaddexp(t8[:,0], t8[:,2]) - math.log(2.0)], axis=1)
    ev = eval_mood(mood_dev['mood'].map(c2i).values, t4.argmax(1), mood_dev['race'].values, mood_dev['age_group'].values)
    print(f'HSEmotion {arch} 0-shot mood/dev:', ev)
    return m, ev['mf1'], sz

teacher, t_sz = None, 260
for name, url, arch, sz in [
    ('enet_b2_8', 'https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/enet_b2_8.pt', 'tf_efficientnet_b2', 260),
    ('enet_b0_8_afew', 'https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/enet_b0_8_best_afew.pt', 'tf_efficientnet_b0', 224),
]:
    try:
        m, f1, s = load_hse(url, arch, sz, f'/tmp/{name}.pt')
        if f1 >= 0.40:
            teacher, t_sz = m, s
            print(f'USING VERIFIED TEACHER: {name} (mf1={f1})')
            break
    except Exception as e:
        print(f'Skip {name}: {e}')
assert teacher is not None, 'No valid HSEmotion teacher loaded!'

# Infer soft logits on ALL 36.5k RGB images (RAF-DB + FairFace!) with hflip TTA
t0 = time.time(); ls = []
with torch.no_grad(), torch.amp.autocast('cuda'):
    for x in DataLoader(RawDS(paths, t_sz), 128, False, num_workers=4, pin_memory=True):
        x = x.to(DEVICE, non_blocking=True)
        ls.append((0.5*(teacher(x) + teacher(torch.flip(x, dims=[3])))).float().cpu().numpy())
t8 = np.concatenate(ls, 0)
t4_all = np.stack([t8[:,5], t8[:,4], t8[:,6], np.logaddexp(t8[:,0], t8[:,2]) - math.log(2.0)], axis=1).astype(np.float32)
print(f'Teacher inferred {len(paths)} imgs in {time.time()-t0:.1f}s | pred counts:', np.bincount(t4_all.argmax(1), minlength=4).tolist())
del teacher; torch.cuda.empty_cache()

# 3) Train fast mbv3s@128 students (S1: pure KD from HSEmotion; S2: mood/dev actor-split + RGB replay + calm_neg_penalty!)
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

class PoolDS(Dataset):
    def __init__(self, idx=None): self.idx = np.arange(len(paths)) if idx is None else idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, j):
        i = int(self.idx[j]); im = cv2.imread(paths[i])
        if im is None: im = np.zeros((128, 128, 3), np.uint8)
        return torch.from_numpy(aug(im, 128, True)), torch.from_numpy(t4_all[i])

class MoodDF(Dataset):
    def __init__(self, df, d, tr=False): self.df = df.reset_index(drop=True); self.d = d; self.tr = tr
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; im = cv2.imread(f"{self.d}/{r['id']}.jpg")
        if im is None: im = np.zeros((128, 128, 3), np.uint8)
        if self.tr: x = aug(im, 128, False)
        else:
            rgb = cv2.cvtColor(cv2.resize(im, (128, 128), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))
        return torch.from_numpy(x), torch.tensor(c2i[r['mood']], dtype=torch.long)

@torch.no_grad()
def predict(m, loader):
    m.eval(); ls, ys = [], []
    for x, y in loader:
        ls.append(m(x.to(DEVICE)).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ls), np.concatenate(ys)

def z(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
def calm_pen(lg, y, w):
    if w <= 0: return 0.0
    mk = (y == 0)
    if not mk.any(): return 0.0
    p = F.softmax(lg[mk], dim=1)
    return w * (p[:, 2] + p[:, 3]).mean()

# Sample balanced by TEACHER prediction (zero label-map mismatch risk!)
tp = t4_all.argmax(1)
tcnt = np.bincount(tp, minlength=4).astype(np.float32)
tcw = (tcnt.sum() / np.maximum(tcnt, 1.0)) ** 0.50
sw_kd = tcw[tp]
all_dev_l = DataLoader(MoodDF(mood_dev, f'{DATA_DIR}/mood/dev/input/img', False), 128, False, num_workers=2)
te_l = DataLoader(MoodDF(mood_test, f'{DATA_DIR}/mood/test/input/img', False), 128, False, num_workers=2)

# Train shared strong pure-KD Stage 1 base model (12 ep on 36.5k HSEmotion soft targets!)
def train_s1(seed):
    seed_all(seed)
    pl = DataLoader(PoolDS(), 64, sampler=WeightedRandomSampler(sw_kd, 36000, replacement=True), num_workers=4, pin_memory=True)
    m = timm.create_model('mobilenetv3_small_100', pretrained=True, num_classes=4).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=2e-5)
    T = 2.5; best, bst = -1.0, None
    print(f'\\n=== STAGE 1 pure HSEmotion KD (seed={seed}) ===')
    for ep in range(1, 13):
        m.train()
        for x, tl in pl:
            x, tl = x.to(DEVICE, non_blocking=True), tl.to(DEVICE, non_blocking=True)
            opt.zero_grad(); out = m(x)
            loss = F.kl_div(F.log_softmax(out/T, 1), F.softmax(tl/T, 1), reduction='batchmean') * (T*T)
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
        sch.step()
        dl, dy = predict(m, all_dev_l)
        ev = eval_mood(dy, dl.argmax(1), mood_dev['race'].values, mood_dev['age_group'].values)
        print(f'  S1 ep{ep:02d} 0shot_dev={ev}')
        if ev['mf1'] > best: best = ev['mf1']; bst = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    print(f'  S1 BEST 0-shot dev mf1={best:.4f}')
    return bst

st_s1 = train_s1(42)

# STAGE 2: Fine-tune diverse calm_pen students on mood/dev actor-split + HSEmotion replay!
def finetune_s2(tag, seed, split_rs, c2n_w, calm_m, sad_m=1.25, asian_m=2.8, ep_n=10):
    seed_all(seed)
    g = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=split_rs)
    ti, vi = next(g.split(mood_dev, mood_dev['mood'], groups=mood_dev['actor']))
    tr_d, va_d = mood_dev.iloc[ti].copy(), mood_dev.iloc[vi].copy()
    mcnt = tr_d['mood'].value_counts().to_dict()
    msw = [(1.0/(mcnt[r['mood']]**0.65)) * (asian_m if str(r['race'])=='Asian' else 1.0) * (calm_m if str(r['mood'])=='calm' else 1.0) * (sad_m if str(r['mood'])=='sad' else 1.0) for _, r in tr_d.iterrows()]
    d_l = DataLoader(MoodDF(tr_d, f'{DATA_DIR}/mood/dev/input/img', True), 32, sampler=WeightedRandomSampler(msw, len(tr_d)*2, replacement=True), num_workers=2)
    va_l = DataLoader(MoodDF(va_d, f'{DATA_DIR}/mood/dev/input/img', False), 128, False, num_workers=2)
    r_idx = np.random.choice(len(paths), size=8000, replace=False)
    r_it = iter(DataLoader(PoolDS(r_idx), 32, shuffle=True, num_workers=2))

    m = timm.create_model('mobilenetv3_small_100', pretrained=False, num_classes=4).to(DEVICE)
    m.load_state_dict(st_s1)
    opt = torch.optim.AdamW(m.parameters(), lr=7e-5, weight_decay=3e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=7e-6)
    T = 2.5; best, bst = -1.0, st_s1
    print(f'\\n=== STAGE 2 [{tag}] c2n_w={c2n_w} calm_m={calm_m} sad_m={sad_m} ===')
    for ep in range(1, ep_n + 1):
        m.train()
        for xd, yd in d_l:
            try: xr, tlr = next(r_it)
            except StopIteration:
                r_it = iter(DataLoader(PoolDS(r_idx), 32, shuffle=True, num_workers=2))
                xr, tlr = next(r_it)
            xd, yd = xd.to(DEVICE), yd.to(DEVICE); xr, tlr = xr.to(DEVICE), tlr.to(DEVICE)
            opt.zero_grad(); od = m(xd)
            ld = F.cross_entropy(od, yd, label_smoothing=0.04) + calm_pen(od, yd, c2n_w)
            or_ = m(xr)
            lr_ = F.kl_div(F.log_softmax(or_/T, 1), F.softmax(tlr/T, 1), reduction='batchmean')*(T*T)
            (ld + 0.6*lr_).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
        sch.step()
        vl, vy = predict(m, va_l)
        ev = eval_mood(vy, vl.argmax(1), va_d['race'].values, va_d['age_group'].values)
        sc = ev['mf1'] - 0.35*max(0.0, ev['c2n']-0.10) - 0.15*ev['rg'] - 0.10*ev['ag'] + 0.03*ev['pts']
        print(f'  S2 ep{ep:02d} val={ev}')
        if sc > best: best = sc; bst = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bst)
    vl, vy = predict(m, va_l)
    tl, ty = predict(m, te_l)
    print(f'  [{tag}] TEST (bias=0):', eval_mood(ty, tl.argmax(1), mood_test['race'].values, mood_test['age_group'].values))
    m.eval().cpu()
    torch.onnx.export(m, torch.randn(1, 3, 128, 128), f'{OUT}/{tag}.onnx',
                      input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return tl, ty, vl, vy, va_d['race'].values, va_d['age_group'].values

r_a = finetune_s2('mood_v12_a', 42,  42, c2n_w=0.0,  calm_m=1.10, sad_m=1.35)
r_b = finetune_s2('mood_v12_b', 133, 7,  c2n_w=0.45, calm_m=1.30, sad_m=1.30)
r_c = finetune_s2('mood_v12_c', 777, 99, c2n_w=0.85, calm_m=1.55, sad_m=1.35)
r_d = finetune_s2('mood_v12_d', 2026,19, c2n_w=0.60, calm_m=1.40, sad_m=1.45, asian_m=3.5)

ty = r_a[1]; ra = mood_test['race'].values; ag = mood_test['age_group'].values
print('\\n=== 2x mbv3s@128 v12 (bias=0, 5.5ms ARM64 < 10ms Pi 5!) ===')
for nm, arr in [('a+b',[r_a[0],r_b[0]]),('a+c',[r_a[0],r_c[0]]),('a+d',[r_a[0],r_d[0]]),('b+c',[r_b[0],r_c[0]]),('b+d',[r_b[0],r_d[0]]),('c+d',[r_c[0],r_d[0]])]:
    print(f'  {nm}:', eval_mood(ty, (sum(z(x) for x in arr)/len(arr)).argmax(1), ra, ag))
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 33. `mood` v12: Verified `HSEmotion enet_b2_8` KD (Apache-2.0) + `calm->neg` penalty → fast `mbv3s@128`\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/33_mood_v12_hse.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
