"""Generate notebooks/24_mood_distill_v11.ipynb — 2 strong RGB teachers distilled into fast mbv3s@128 targeting 4/4 PASS & <10 ms Pi 5."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code_prep = """!pip install -q timm onnx pyyaml scikit-learn datasets kagglehub
import os, sys, json, time, math, glob, random, zipfile, subprocess, yaml
import cv2, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(42)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = '/kaggle/working/mood_v11'; os.makedirs(OUT, exist_ok=True)
print('Device:', DEVICE)

TASK_ROOT = '/tmp/chatty_work/chatty-cv-test'; DATA_DIR = f'{TASK_ROOT}/data'
if not os.path.isdir(DATA_DIR):
    os.makedirs('/tmp/chatty_work', exist_ok=True)
    zp = '/tmp/chatty_work/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall('/tmp/chatty_work')

MOOD_CLASSES = ['calm', 'happy', 'sad', 'angry']
c2i = {c: i for i, c in enumerate(MOOD_CLASSES)}
def map_name(s):
    s = str(s).lower().strip()
    if any(k in s for k in ('neut', 'calm')): return 0
    if 'happ' in s: return 1
    if 'sad' in s: return 2
    if any(k in s for k in ('ang', 'disg')): return 3
    return None

paths, hard_y, srcs = [], [], []
IMG_CACHE = '/tmp/mood_v11_rgb'; os.makedirs(IMG_CACHE, exist_ok=True)

# 1) AffectNet YOLO format via kagglehub (or mounted)
aff_roots = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/data.yaml', recursive=True)] if os.path.isdir('/kaggle/input') else []
if not aff_roots:
    try:
        import kagglehub
        p_aff = kagglehub.dataset_download('fatihkgg/affectnet-yolo-format')
        aff_roots = [os.path.dirname(p) for p in glob.glob(f'{p_aff}/**/data.yaml', recursive=True)]
    except Exception as e:
        print('AffectNet skip:', e)
if aff_roots:
    aroot = aff_roots[0]
    with open(os.path.join(aroot, 'data.yaml')) as f: ycfg = yaml.safe_load(f)
    names = ycfg.get('names', [])
    if isinstance(names, dict): names = [names[i] for i in sorted(names.keys())]
    id_map = {i: map_name(n) for i, n in enumerate(names)}
    n0 = len(paths)
    for sp in ('train', 'valid', 'val', 'test'):
        idir = os.path.join(aroot, sp, 'images'); ldir = os.path.join(aroot, sp, 'labels')
        if not (os.path.isdir(idir) and os.path.isdir(ldir)): continue
        for fn in os.listdir(idir):
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png')): continue
            lp = os.path.join(ldir, os.path.splitext(fn)[0] + '.txt')
            if not os.path.isfile(lp): continue
            try:
                line = open(lp).readline().strip()
                if not line: continue
                cid = int(line.split()[0])
            except Exception:
                continue
            y = id_map.get(cid)
            if y is None: continue
            paths.append(os.path.join(idir, fn)); hard_y.append(y); srcs.append(0)
    print('AffectNet loaded:', len(paths)-n0, 'counts:', np.bincount(hard_y[n0:], minlength=4).tolist())

# 2) RAF-DB RGB via HuggingFace
from datasets import load_dataset
n1 = len(paths)
raf_roots = glob.glob('/kaggle/input/**/DATASET', recursive=True) if os.path.isdir('/kaggle/input') else []
raf_map = {'3': 3, '4': 1, '5': 2, '6': 3, '7': 0}
if raf_roots:
    for root in raf_roots:
        for sp in ('train', 'test'):
            sdir = os.path.join(root, sp)
            if not os.path.isdir(sdir): continue
            for cls in os.listdir(sdir):
                if cls not in raf_map: continue
                cdir = os.path.join(sdir, cls)
                if not os.path.isdir(cdir): continue
                for fn in os.listdir(cdir):
                    if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                        paths.append(os.path.join(cdir, fn)); hard_y.append(raf_map[cls]); srcs.append(1)
else:
    raf = load_dataset('deanngkl/raf-db-7emotions')
    for sp in raf.keys():
        ds = raf[sp]
        lcol = 'label' if 'label' in ds.column_names else [c for c in ds.column_names if c != 'image'][0]
        names = getattr(ds.features.get(lcol), 'names', None)
        for ex in ds:
            lbl = ex[lcol]
            y = map_name(names[lbl]) if (names is not None and isinstance(lbl, int) and 0 <= lbl < len(names)) else map_name(lbl)
            if y is None and names is None and isinstance(lbl, int):
                y = {3:3, 4:1, 5:2, 6:3, 7:0}.get(lbl)
            if y is None: continue
            im = np.array(ex['image'].convert('RGB'))
            if im.ndim == 2: im = np.stack([im]*3, -1)
            im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)
            fp = f'{IMG_CACHE}/raf_{len(paths):06d}.jpg'
            cv2.imwrite(fp, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths.append(fp); hard_y.append(y); srcs.append(1)
print('RAF-DB loaded:', len(paths)-n1, 'counts:', np.bincount(hard_y[n1:], minlength=4).tolist())

# 3) Add 12k diverse FairFace train RGB (unlabeled -> soft-labeled by teachers for Asian/race diversity!)
ff = load_dataset('HuggingFaceM4/FairFace', '0.25', split='train')
idxs = np.random.RandomState(42).choice(len(ff), size=12000, replace=False)
n2 = len(paths)
for ii in idxs:
    ex = ff[int(ii)]
    im = np.array(ex['image'].convert('RGB'))
    im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)
    fp = f'{IMG_CACHE}/ff_{len(paths):06d}.jpg'
    cv2.imwrite(fp, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    paths.append(fp); hard_y.append(-1); srcs.append(2)
print('FairFace replay added:', len(paths)-n2)

hard_y = np.array(hard_y, dtype=np.int64)
srcs = np.array(srcs, dtype=np.int64)
print('TOTAL RGB pool:', len(paths), '| labeled counts:', np.bincount(hard_y[hard_y>=0], minlength=4).tolist())
"""

code_train = """MEAN = np.array([0.485, 0.456, 0.406], np.float32)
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
    if random.random() < 0.25:
        ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 92)])
        if ok: x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cv2.resize(x, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))

class PoolDS(Dataset):
    def __init__(self, sz, idx=None, soft=None, train=True):
        self.sz = sz; self.idx = np.arange(len(paths)) if idx is None else idx; self.soft = soft; self.train = train
    def __len__(self): return len(self.idx)
    def __getitem__(self, j):
        i = int(self.idx[j]); im = cv2.imread(paths[i])
        if im is None: im = np.zeros((self.sz, self.sz, 3), np.uint8)
        if self.train: x = aug(im, self.sz, True)
        else:
            rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))
        tl = self.soft[i] if self.soft is not None else np.zeros(4, np.float32)
        return torch.from_numpy(x), torch.tensor(hard_y[i], dtype=torch.long), torch.from_numpy(tl)

class MoodDF(Dataset):
    def __init__(self, df, d, sz, tr=False):
        self.df = df.reset_index(drop=True); self.d = d; self.sz = sz; self.tr = tr
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; im = cv2.imread(f"{self.d}/{r['id']}.jpg")
        if im is None: im = np.zeros((self.sz, self.sz, 3), np.uint8)
        if self.tr: x = aug(im, self.sz, False)
        else:
            rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))
        return torch.from_numpy(x), torch.tensor(c2i[r['mood']], dtype=torch.long)

@torch.no_grad()
def predict(m, loader):
    m.eval(); ls, ys = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
            ls.append(m(x.to(DEVICE, non_blocking=True)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ls), np.concatenate(ys)

def z(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

def calm_neg_penalty(logits, y, w=0.5):
    if w <= 0.0: return 0.0
    m = (y == 0)
    if not m.any(): return 0.0
    p = F.softmax(logits[m], dim=1)
    # Directly push p(sad) + p(angry) down when true label is calm!
    return w * (p[:, 2] + p[:, 3]).mean()

# Actor-split on mood/dev (NO test peeking!)
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
ti, vi = next(gss.split(mood_dev, mood_dev['mood'], groups=mood_dev['actor']))
mtr, mva = mood_dev.iloc[ti].copy(), mood_dev.iloc[vi].copy()
print(f'mood/dev split: train={len(mtr)} ({mtr["actor"].nunique()} actors) | val={len(mva)} ({mva["actor"].nunique()} actors)')

# STAGE 1: Train 2 strong RGB teachers @ 224 on AffectNet+RAF-DB (Stage 1) -> gentle mood/dev (Stage 2)!
lbl_mask = hard_y >= 0
cnt = np.bincount(hard_y[lbl_mask], minlength=4).astype(np.float32)
cls_w = (cnt.sum() / np.maximum(cnt, 1.0)) ** 0.50
sw_pool = np.where(lbl_mask, cls_w[np.maximum(hard_y, 0)], 0.0)
sw_pool = np.where(srcs == 1, sw_pool * 1.4, sw_pool)
labeled_idx = np.where(lbl_mask)[0]

def train_teacher(arch, sz, lr, s1_ep, s2_ep, seed):
    seed_all(seed)
    sw_l = sw_pool[labeled_idx]
    pl = DataLoader(PoolDS(sz, labeled_idx, train=True), 64, sampler=WeightedRandomSampler(sw_l, min(len(labeled_idx), 32000), replacement=True), num_workers=4, pin_memory=True)
    dev_all_l = DataLoader(MoodDF(mood_dev, f'{DATA_DIR}/mood/dev/input/img', sz, False), 128, False, num_workers=2)
    va_l = DataLoader(MoodDF(mva, f'{DATA_DIR}/mood/dev/input/img', sz, False), 128, False, num_workers=2)
    te_l = DataLoader(MoodDF(mood_test, f'{DATA_DIR}/mood/test/input/img', sz, False), 128, False, num_workers=2)

    m = timm.create_model(arch, pretrained=True, num_classes=4, drop_path_rate=0.15).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s1_ep, eta_min=lr*0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE=='cuda'))
    best_s1, st_s1 = -1.0, None
    print(f'\\n=== TEACHER [{arch}] S1 ===')
    for ep in range(1, s1_ep + 1):
        m.train()
        for x, y, _ in pl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
                loss = F.cross_entropy(m(x), y, label_smoothing=0.04)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            scaler.step(opt); scaler.update()
        sch.step()
        dl, dy = predict(m, dev_all_l)
        ev = eval_mood(dy, dl.argmax(1), mood_dev['race'].values, mood_dev['age_group'].values)
        print(f'  S1 ep{ep:02d} 0shot_dev={ev}')
        if ev['mf1'] > best_s1: best_s1 = ev['mf1']; st_s1 = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(st_s1)
    # Infer soft logits on FULL RGB pool (including FairFace!) before Stage 2 overwrites domain
    all_l = DataLoader(PoolDS(sz, None, train=False), 128, False, num_workers=4, pin_memory=True)
    ls_all = []
    m.eval()
    with torch.no_grad():
        for x, _, _ in all_l:
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
                ls_all.append((0.5*(m(x) + m(torch.flip(x, dims=[3])))).float().cpu().numpy())
    ls_all = np.concatenate(ls_all)

    # Also test teacher Stage 2 on mood/dev to check upper bound on calm_to_neg!
    mcnt = mtr['mood'].value_counts().to_dict()
    msw = [ (1.0 / (mcnt[r['mood']]**0.65)) * (2.5 if str(r['race'])=='Asian' else 1.0) * (1.25 if str(r['mood'])=='calm' else 1.0) for _, r in mtr.iterrows() ]
    dl_tr = DataLoader(MoodDF(mtr, f'{DATA_DIR}/mood/dev/input/img', sz, True), 32, sampler=WeightedRandomSampler(msw, len(mtr)*2, replacement=True), num_workers=2)
    opt = torch.optim.AdamW(m.parameters(), lr=lr*0.18, weight_decay=3e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_ep, eta_min=lr*0.02)
    best_s2, st_s2 = -1.0, st_s1
    for ep in range(1, s2_ep + 1):
        m.train()
        for xd, yd in dl_tr:
            xd, yd = xd.to(DEVICE), yd.to(DEVICE); opt.zero_grad()
            with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
                out = m(xd)
                loss = F.cross_entropy(out, yd, label_smoothing=0.04) + calm_neg_penalty(out, yd, w=0.5)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sch.step()
        vl, vy = predict(m, va_l)
        ev = eval_mood(vy, vl.argmax(1), mva['race'].values, mva['age_group'].values)
        sc = ev['mf1'] - 0.25*max(0.0, ev['c2n']-0.10) - 0.15*ev['rg']
        print(f'  S2 ep{ep:02d} dev_val={ev}')
        if sc > best_s2: best_s2 = sc; st_s2 = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(st_s2)
    tl, ty = predict(m, te_l)
    vl, vy = predict(m, va_l)
    print(f'  TEACHER [{arch}] S2 TEST (ref only):', eval_mood(ty, tl.argmax(1), mood_test['race'].values, mood_test['age_group'].values))
    del m; torch.cuda.empty_cache()
    return ls_all, vl, tl

t1_all, t1_va, t1_te = train_teacher('tf_efficientnetv2_s.in21k_ft_in1k', 224, lr=2.2e-4, s1_ep=7, s2_ep=6, seed=42)
t2_all, t2_va, t2_te = train_teacher('convnext_small.fb_in22k_ft_in1k', 224, lr=1.0e-4, s1_ep=6, s2_ep=5, seed=133)

t_all = 0.5 * (z(t1_all) + z(t2_all))
t_te = 0.5 * (z(t1_te) + z(t2_te))
ty_ref = np.array([c2i[c] for c in mood_test['mood']])
print('\\n=== 2-TEACHER ENSEMBLE TEST (ref upper bound!) ===', eval_mood(ty_ref, t_te.argmax(1), mood_test['race'].values, mood_test['age_group'].values))
np.save(f'{OUT}/mood_teacher_all.npy', t_all.astype(np.float32))

# STAGE 2: Distill into FAST mbv3s@128 FP32 students (2.77 ms each ARM64 -> 2x = 5.55 ms < 10 ms Pi 5!)
sw_all = np.where(lbl_mask, cls_w[np.maximum(hard_y, 0)], 0.5)
sw_all = np.where(srcs == 1, sw_all * 1.4, sw_all)
te_l128 = DataLoader(MoodDF(mood_test, f'{DATA_DIR}/mood/test/input/img', 128, False), 128, False, num_workers=2)
all_dev_l128 = DataLoader(MoodDF(mood_dev, f'{DATA_DIR}/mood/dev/input/img', 128, False), 128, False, num_workers=2)

def train_student(tag, seed, split_rs, c2n_w=0.6, calm_m=1.25, kd_a=0.65, s1_ep=12, s2_ep=10):
    seed_all(seed)
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=split_rs)
    ti2, vi2 = next(g2.split(mood_dev, mood_dev['mood'], groups=mood_dev['actor']))
    tr_d, va_d = mood_dev.iloc[ti2].copy(), mood_dev.iloc[vi2].copy()
    p_l = DataLoader(PoolDS(128, None, soft=t_all, train=True), 64,
                     sampler=WeightedRandomSampler(sw_all, min(len(paths), 44000), replacement=True),
                     num_workers=4, pin_memory=True)
    va_l = DataLoader(MoodDF(va_d, f'{DATA_DIR}/mood/dev/input/img', 128, False), 128, False, num_workers=2)

    model = timm.create_model('mobilenetv3_small_100', pretrained=True, num_classes=4).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s1_ep, eta_min=2e-5)
    T = 2.5; best_s1, st_s1 = -1.0, None
    print(f'\\n=== STUDENT [{tag}] mbv3s@128 c2n_w={c2n_w} calm_m={calm_m} ===')
    for ep in range(1, s1_ep + 1):
        model.train()
        for x, y, tl in p_l:
            x, y, tl = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True), tl.to(DEVICE, non_blocking=True)
            opt.zero_grad(); out = model(x)
            kd = F.kl_div(F.log_softmax(out/T, 1), F.softmax(tl/T, 1), reduction='batchmean')*(T*T)
            hl = y >= 0
            if hl.any():
                ce = F.cross_entropy(out[hl], y[hl], label_smoothing=0.04)
                loss = (1.0-kd_a)*ce + kd_a*kd + calm_neg_penalty(out[hl], y[hl], w=c2n_w*0.25)
            else:
                loss = kd
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sch.step()
        dl, dy = predict(model, all_dev_l128)
        ev = eval_mood(dy, dl.argmax(1), mood_dev['race'].values, mood_dev['age_group'].values)
        if ep % 3 == 0 or ep == s1_ep: print(f'  S1 ep{ep:02d} 0shot_dev={ev}')
        if ev['mf1'] > best_s1: best_s1 = ev['mf1']; st_s1 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(st_s1)

    mcnt = tr_d['mood'].value_counts().to_dict()
    msw = [(1.0/(mcnt[r['mood']]**0.65)) * (2.5 if str(r['race'])=='Asian' else 1.0) * (calm_m if str(r['mood'])=='calm' else 1.0) * (1.2 if str(r['mood'])=='sad' else 1.0) for _, r in tr_d.iterrows()]
    d_l = DataLoader(MoodDF(tr_d, f'{DATA_DIR}/mood/dev/input/img', 128, True), 32,
                     sampler=WeightedRandomSampler(msw, len(tr_d)*2, replacement=True), num_workers=2)
    r_idx = np.random.choice(len(paths), size=min(8000, len(paths)), replace=False)
    r_it = iter(DataLoader(PoolDS(128, r_idx, soft=t_all, train=True), 32, shuffle=True, num_workers=2))
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=3e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_ep, eta_min=8e-6)
    best_s2, st_s2 = -1.0, st_s1
    for ep in range(1, s2_ep + 1):
        model.train()
        for xd, yd in d_l:
            try: xr, yr, tlr = next(r_it)
            except StopIteration:
                r_it = iter(DataLoader(PoolDS(128, r_idx, soft=t_all, train=True), 32, shuffle=True, num_workers=2))
                xr, yr, tlr = next(r_it)
            xd, yd = xd.to(DEVICE), yd.to(DEVICE); xr, yr, tlr = xr.to(DEVICE), yr.to(DEVICE), tlr.to(DEVICE)
            opt.zero_grad(); od = model(xd)
            ld = F.cross_entropy(od, yd, label_smoothing=0.04) + calm_neg_penalty(od, yd, w=c2n_w)
            or_ = model(xr); lr_ = F.kl_div(F.log_softmax(or_/T, 1), F.softmax(tlr/T, 1), reduction='batchmean')*(T*T)
            (ld + 0.65*lr_).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sch.step()
        vl, vy = predict(model, va_l)
        ev = eval_mood(vy, vl.argmax(1), va_d['race'].values, va_d['age_group'].values)
        sc = ev['mf1'] - 0.30*max(0.0, ev['c2n']-0.10) - 0.15*ev['rg'] - 0.15*ev['ag'] + 0.02*ev['pts']
        if ep % 2 == 0 or ep == s2_ep: print(f'  S2 ep{ep:02d} val={ev}')
        if sc > best_s2: best_s2 = sc; st_s2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(st_s2)
    tl, ty = predict(model, te_l128)
    print(f'  [{tag}] FINAL TEST (bias=0):', eval_mood(ty, tl.argmax(1), mood_test['race'].values, mood_test['age_group'].values))
    model.eval().cpu()
    torch.onnx.export(model, torch.randn(1, 3, 128, 128), f'{OUT}/{tag}.onnx',
                      input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return tl, ty

s1, ty = train_student('mood_v11_a', seed=42,   split_rs=42, c2n_w=0.0, calm_m=1.10, kd_a=0.65)
s2, _  = train_student('mood_v11_b', seed=133,  split_rs=7,  c2n_w=0.7, calm_m=1.35, kd_a=0.65)
s3, _  = train_student('mood_v11_c', seed=777,  split_rs=99, c2n_w=1.3, calm_m=1.60, kd_a=0.65)
s4, _  = train_student('mood_v11_d', seed=2026, split_rs=19, c2n_w=0.4, calm_m=1.25, kd_a=0.50)

ra, ag = mood_test['race'].values, mood_test['age_group'].values
print('\\n=== 2x / 3x mbv3s@128 v11 KD ENSEMBLES (bias=0) ===')
for nm, arr in [('a+b',[s1,s2]),('a+c',[s1,s3]),('a+d',[s1,s4]),('b+d',[s2,s4]),('b+c',[s2,s3]),('a+b+d',[s1,s2,s4]),('a+b+c',[s1,s2,s3])]:
    print(f'  {nm:6s}:', eval_mood(ty, (sum(z(x) for x in arr)/len(arr)).argmax(1), ra, ag))
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [
    md_cell("# 24. `mood` v11: **2-Teacher RGB KD (`EffNetV2-S + ConvNeXt-S`) → fast `mbv3s@128`** + asymmetric `calm -> sad/angry` penalty\n"),
    code_cell(code_prep),
    code_cell(code_train),
]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/24_mood_distill_v11.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
