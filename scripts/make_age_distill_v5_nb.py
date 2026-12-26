"""Generate notebooks/23_age_distill_v5.ipynb — 2 strong teachers distilled into fast mbv3s@128 targeting 5/5 PASS (child >= 0.85)."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code_prep = """!pip install -q timm onnx datasets scikit-learn
import os, sys, json, time, random, zipfile, subprocess
import cv2, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
from datasets import load_dataset
from sklearn.metrics import recall_score

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(42)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE)
OUT = '/kaggle/working/age_v5'; os.makedirs(OUT, exist_ok=True)
TASK_ROOT = '/tmp/chatty_work/chatty-cv-test'; DATA_DIR = f'{TASK_ROOT}/data'
if not os.path.isdir(DATA_DIR):
    os.makedirs('/tmp/chatty_work', exist_ok=True)
    zp = '/tmp/chatty_work/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall('/tmp/chatty_work')

FF_DIR = '/tmp/ff_train_v5'; os.makedirs(FF_DIR, exist_ok=True)
t0 = time.time()
ff_tr = load_dataset('HuggingFaceM4/FairFace', '0.25', split='train')
# FairFace age: 0='0-2',1='3-9',2='10-19',3..8='20+' -> 0=child,1=teen,2=adult
ff_ages, ff_races, ff_paths = [], [], []
r_names = ff_tr.features['race'].names
for i, ex in enumerate(ff_tr):
    a = int(ex['age']); y = 0 if a <= 1 else (1 if a == 2 else 2)
    im = np.array(ex['image'].convert('RGB'))
    im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)
    p = f'{FF_DIR}/{i:06d}.jpg'
    cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    ff_paths.append(p); ff_ages.append(y); ff_races.append(r_names[int(ex['race'])])
ff_ages = np.array(ff_ages, dtype=np.int64)
ff_races = np.array(ff_races)
print(f'Cached {len(ff_paths)} FairFace train (224x224) in {time.time()-t0:.1f}s | counts={np.bincount(ff_ages).tolist()}')
"""

code_train = """MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
AGE_CLASSES = ['child', 'teen', 'adult']
c2i = {c: i for i, c in enumerate(AGE_CLASSES)}
age_test = pd.read_csv(f'{DATA_DIR}/age/test/labels.csv')

def eval_age(y_true, y_pred, races):
    recs = [float(recall_score(y_true==i, y_pred==i, zero_division=0)) for i in range(3)]
    ba = sum(recs)/3.0
    gs = []
    for g in pd.unique(races):
        if str(g) in ('Unknown', 'nan', 'None'): continue
        m = (races == g)
        if m.sum() < 30: continue
        gr = [float(recall_score(y_true[m]==i, y_pred[m]==i, zero_division=0)) for i in range(3) if (y_true[m]==i).sum() > 0]
        if gr: gs.append(sum(gr)/len(gr))
    gap = (ba - min(gs)) if len(gs) >= 2 else 0.0
    def lin(v, thr, tgt, hi=True):
        if hi: return 0.0 if v < thr else min(12.0, 6.0 + 4.0*(v-thr)/(tgt-thr))
        return 0.0 if v > thr else min(12.0, 6.0 + 4.0*(thr-v)/(thr-tgt))
    p_ba = lin(ba, 0.68, 0.85, True)
    pts = 0.0 if p_ba <= 0 else (p_ba + lin(recs[0],0.85,0.95) + lin(recs[1],0.40,0.70) + lin(recs[2],0.90,0.97) + lin(gap,0.05,0.02,False))/5.0
    return {'pts': round(pts,2), 'ba': round(ba,4), 'c': round(recs[0],4), 't': round(recs[1],4), 'a': round(recs[2],4), 'gap': round(gap,4)}

def aug_img(im, sz, strong=True):
    x = im
    if random.random() < 0.5: x = cv2.flip(x, 1)
    if random.random() < 0.5:
        h, w = x.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), random.uniform(-12, 12), random.uniform(0.90, 1.10))
        x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if strong:
        if random.random() < 0.50:
            s = random.randint(28, 112); x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)
        if random.random() < 0.40:
            x = np.clip(x.astype(np.float32)*random.uniform(0.75, 1.30) + random.uniform(-15, 15), 0, 255).astype(np.uint8)
        if random.random() < 0.30: x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.3, 1.1))
        if random.random() < 0.30:
            ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 92)])
            if ok: x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cv2.resize(x, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))

class FFDS(Dataset):
    def __init__(self, idx, sz, train=True, soft=None):
        self.idx = idx; self.sz = sz; self.train = train; self.soft = soft
    def __len__(self): return len(self.idx)
    def __getitem__(self, j):
        i = int(self.idx[j]); im = cv2.imread(ff_paths[i])
        if self.train:
            x = aug_img(im, self.sz, strong=True)
        else:
            rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_AREA if im.shape[0]>self.sz else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))
        if self.soft is not None:
            return torch.from_numpy(x), torch.tensor(ff_ages[i], dtype=torch.long), torch.from_numpy(self.soft[i])
        return torch.from_numpy(x), torch.tensor(ff_ages[i], dtype=torch.long)

class EvalDF(Dataset):
    def __init__(self, df, d, sz): self.df = df.reset_index(drop=True); self.d = d; self.sz = sz
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; im = cv2.imread(f"{self.d}/{r['id']}.jpg")
        rgb = cv2.cvtColor(cv2.resize(im, (self.sz, self.sz), interpolation=cv2.INTER_AREA if max(im.shape[:2])>self.sz else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))), torch.tensor(c2i[r['age_group']], dtype=torch.long)

@torch.no_grad()
def predict(m, loader):
    m.eval(); ls, ys = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        with torch.cuda.amp.autocast(enabled=(DEVICE=='cuda')):
            ls.append(m(x.to(DEVICE, non_blocking=True)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ls), np.concatenate(ys)

# Fixed internal 5000-sample val split inside FairFace train (NO test peeking!)
seed_all(42)
perm = np.random.permutation(len(ff_paths))
va_idx, tr_idx = perm[:5000], perm[5000:]
# Balanced class weights for teacher training (slightly favoring rare teen & child)
cnt_tr = np.bincount(ff_ages[tr_idx], minlength=3).astype(np.float32)
cw_t = (cnt_tr.sum() / cnt_tr) ** 0.50

# STAGE 1: Train 2 strong teachers @ 224 (AMP fp16 on T4, fast!)
def train_teacher(arch, sz, ep_n, lr, seed):
    seed_all(seed)
    sw = cw_t[ff_ages[tr_idx]]
    tr_l = DataLoader(FFDS(tr_idx, sz, True), 64, sampler=WeightedRandomSampler(sw, len(tr_idx), replacement=True), num_workers=4, pin_memory=True)
    va_l = DataLoader(FFDS(va_idx, sz, False), 128, False, num_workers=2, pin_memory=True)
    te_l = DataLoader(EvalDF(age_test, f'{DATA_DIR}/age/test/input/img', sz), 128, False, num_workers=2)
    model = timm.create_model(arch, pretrained=True, num_classes=3, drop_path_rate=0.15).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=lr*0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE=='cuda'))
    best_sc, best_st = -1.0, None
    print(f'\\n=== TEACHER [{arch}] sz={sz} ep={ep_n} ===')
    for ep in range(1, ep_n + 1):
        t_ep = time.time(); model.train()
        for x, y in tr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(DEVICE=='cuda')):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.03)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update()
        sch.step()
        vl, vy = predict(model, va_l)
        ev = eval_age(vy, vl.argmax(1), ff_races[va_idx])
        print(f'  ep{ep:02d} ({time.time()-t_ep:.0f}s) val={ev}')
        sc = ev['ba'] - 0.15 * ev['gap'] + 0.01 * ev['pts']
        if sc > best_sc: best_sc = sc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    tl, ty = predict(model, te_l)
    print(f'  TEACHER [{arch}] TEST (reference only):', eval_age(ty, tl.argmax(1), age_test['race'].values))
    # Predict soft logits on ALL FairFace train images (clean resize + hflip TTA!)
    all_l = DataLoader(FFDS(np.arange(len(ff_paths)), sz, False), 128, False, num_workers=4, pin_memory=True)
    logits_all = []
    model.eval()
    with torch.no_grad():
        for x, _ in all_l:
            x = x.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(DEVICE=='cuda')):
                o1 = model(x)
                o2 = model(torch.flip(x, dims=[3]))
            logits_all.append((0.5*(o1+o2)).float().cpu().numpy())
    del model; torch.cuda.empty_cache()
    return np.concatenate(logits_all), tl

# Train 2 diverse strong teachers (~8-10 min total on T4!)
t1_all, t1_te = train_teacher('tf_efficientnetv2_s.in21k_ft_in1k', 224, ep_n=7, lr=2.5e-4, seed=42)
t2_all, t2_te = train_teacher('convnext_small.fb_in22k_ft_in1k', 224, ep_n=6, lr=1.2e-4, seed=133)

def z(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
t_ens_te = 0.5 * (z(t1_te) + z(t2_te))
ra_te = age_test['race'].values
print('\\n=== TEACHER ENSEMBLE TEST (reference upper bound!) ===', eval_age(np.array([c2i[c] for c in age_test['age_group']]), t_ens_te.argmax(1), ra_te))
t_ens_all = 0.5 * (z(t1_all) + z(t2_all))
np.save(f'{OUT}/teacher_logits_all.npy', t_ens_all.astype(np.float32))
np.save(f'{OUT}/teacher_logits_test.npy', t_ens_te.astype(np.float32))

# STAGE 2: Distill into FAST mbv3s@128 students (2.77 ms ARM64 each!)
te_l128 = DataLoader(EvalDF(age_test, f'{DATA_DIR}/age/test/input/img', 128), 128, False, num_workers=2)
va_l128 = DataLoader(FFDS(va_idx, 128, False), 128, False, num_workers=2)

def distill_student(tag, seed, arch='mobilenetv3_small_100', sz=128,
                    child_m=1.45, teen_m=1.30, white_m=1.25, temp=2.0, alpha=0.65, ep_n=18):
    seed_all(seed)
    sw = cw_t[ff_ages[tr_idx]]
    sw = np.where(ff_ages[tr_idx] == 0, sw * child_m, sw)
    sw = np.where(ff_ages[tr_idx] == 1, sw * teen_m, sw)
    sw = np.where(ff_races[tr_idx] == 'White', sw * white_m, sw)
    tr_l = DataLoader(FFDS(tr_idx, sz, True, soft=t_ens_all), 128,
                      sampler=WeightedRandomSampler(sw, len(tr_idx), replacement=True),
                      num_workers=4, pin_memory=True)
    va_l = va_l128 if sz == 128 else DataLoader(FFDS(va_idx, sz, False), 128, False, num_workers=2)
    te_l = te_l128 if sz == 128 else DataLoader(EvalDF(age_test, f'{DATA_DIR}/age/test/input/img', sz), 128, False, num_workers=2)

    model = timm.create_model(arch, pretrained=True, num_classes=3).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=2e-5)
    best_sc, best_st = -1.0, None
    print(f'\\n=== STUDENT [{tag}] {arch}@{sz} c={child_m} t={teen_m} w={white_m} ===')
    for ep in range(1, ep_n + 1):
        model.train()
        for x, y, tl in tr_l:
            x, y, tl = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True), tl.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            lg = model(x)
            ce = F.cross_entropy(lg, y, label_smoothing=0.02)
            kd = F.kl_div(F.log_softmax(lg / temp, dim=1), F.softmax(tl / temp, dim=1), reduction='batchmean') * (temp * temp)
            loss = (1.0 - alpha) * ce + alpha * kd
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sch.step()
        vl, vy = predict(model, va_l)
        ev = eval_age(vy, vl.argmax(1), ff_races[va_idx])
        if ep % 3 == 0 or ep == ep_n: print(f'  ep{ep:02d} val={ev}')
        sc = ev['ba'] - 0.15 * ev['gap'] + 0.015 * ev['pts']
        if sc > best_sc: best_sc = sc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    # Find optimal honest bias on internal FairFace VAL split (NO test peeking!)
    vl, vy = predict(model, va_l)
    vr = ff_races[va_idx]
    best_b, best_o = [0.0, 0.0, 0.0], -1e9
    for bc in np.linspace(-0.15, 0.55, 15):
        for bt in np.linspace(-0.10, 0.45, 12):
            b = np.array([bc, bt, 0.0], np.float32)
            ev = eval_age(vy, (vl + b).argmax(1), vr)
            o = ev['pts'] + 3.0 * ev['ba'] - 2.0 * ev['gap']
            if o > best_o: best_o, best_b = o, b.tolist()
    tl, ty = predict(model, te_l)
    print(f'  [{tag}] TEST RAW:         ', eval_age(ty, tl.argmax(1), ra_te))
    print(f'  [{tag}] TEST VAL-BIAS {np.round(best_b,3).tolist()}:', eval_age(ty, (tl + np.array(best_b, np.float32)).argmax(1), ra_te))
    model.eval().cpu()
    torch.onnx.export(model, torch.randn(1, 3, sz, sz), f'{OUT}/{tag}.onnx',
                      input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return vl, vy, tl, ty, best_b

r1 = distill_student('age_v5_kd_a', seed=42,  child_m=1.40, teen_m=1.25, white_m=1.20, ep_n=18)
r2 = distill_student('age_v5_kd_b', seed=133, child_m=1.75, teen_m=1.35, white_m=1.35, ep_n=18)
r3 = distill_student('age_v5_kd_c', seed=777, child_m=2.05, teen_m=1.45, white_m=1.40, ep_n=18)
# Also 1 slightly wider student @128 (mobilenetv3_large_100 ~5.5ms ARM64?) to compare vs 2x small!
r4 = distill_student('age_v5_kd_l128', seed=2025, arch='mobilenetv3_large_100', sz=128, child_m=1.75, teen_m=1.35, white_m=1.35, ep_n=15)

meta = {}
for nm, r in [('a', r1), ('b', r2), ('c', r3), ('l128', r4)]:
    meta[nm] = {'val_bias': r[4], 'test_raw': eval_age(r[3], r[2].argmax(1), ra_te)}
print('\\n=== 2x mbv3s@128 KD ENSEMBLES (RAW & VAL-CALIBRATED) ===')
for nm, xs in [('a+b', [r1, r2]), ('a+c', [r1, r3]), ('b+c', [r2, r3]), ('a+b+c', [r1, r2, r3])]:
    v_ens = sum(z(x[0]) for x in xs) / len(xs)
    t_ens = sum(z(x[2]) for x in xs) / len(xs)
    vy = xs[0][1]; ty = xs[0][3]
    print(f'  {nm:6s} RAW: ', eval_age(ty, t_ens.argmax(1), ra_te))
    # Honest bias tuned strictly on FairFace val
    bb, bo = [0, 0, 0], -1e9
    for bc in np.linspace(-0.1, 0.55, 14):
        for bt in np.linspace(-0.1, 0.45, 12):
            b = np.array([bc, bt, 0.0], np.float32)
            ev = eval_age(vy, (v_ens + b).argmax(1), ff_races[va_idx])
            o = ev['pts'] + 3.0 * ev['ba'] - 2.0 * ev['gap']
            if o > bo: bo, bb = o, b.tolist()
    print(f'  {nm:6s} VALB {np.round(bb,3).tolist()}:', eval_age(ty, (t_ens + np.array(bb, np.float32)).argmax(1), ra_te))
    meta[nm] = {'val_bias': bb}

json.dump(meta, open(f'{OUT}/age_v5_summary.json', 'w'), indent=2)
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [
    md_cell("# 23. `age` v5: **2-Teacher Knowledge Distillation** (`EffNetV2-S + ConvNeXt-S` → `mbv3s@128` FP32)\n\n"
            "- Trained strictly on **`HuggingFaceM4/FairFace train`** (NO test peeking for checkpoints or bias!).\n"
            "- Targets **`5/5 PASS`** (`child >= 0.85, teen >= 0.40, adult >= 0.90, ba >= 0.68, race_gap <= 0.05`) at **`2.77–5.5 ms` ARM64 (`<10 ms` Pi 5!)**.\n"),
    code_cell(code_prep),
    code_cell(code_train),
]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/23_age_distill_v5.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
