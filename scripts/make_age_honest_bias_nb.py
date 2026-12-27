"""Generate notebooks/32_age_honest_bias.ipynb — honest logit_bias selection STRICTLY on FairFace train held-out split (zero test peeking!)."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q onnxruntime datasets scikit-learn opencv-python-headless
import os, sys, json, time, random, zipfile, subprocess
import cv2, numpy as np, pandas as pd, onnxruntime as ort
from datasets import load_dataset
from sklearn.metrics import recall_score

OUT = '/kaggle/working/age_bias'; os.makedirs(OUT, exist_ok=True)
MOD = '/tmp/models'; os.makedirs(MOD, exist_ok=True)
subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'{MOD}/age_v5_kd_a.onnx',
                'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.2-cand/age_v5_kd_a.onnx'], check=True)
subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'{MOD}/age_v4_c.onnx',
                'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.1-models/age_v4_c.onnx'], check=True)
subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'{MOD}/age_v5_kd_c.onnx',
                'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.2-cand/age_v5_kd_c.onnx'], check=True)

# EXACT same seed=42 internal 5k val split inside FairFace TRAIN (never touches FairFace val / age test!)
ff_tr = load_dataset('HuggingFaceM4/FairFace', '0.25', split='train')
r_names = ff_tr.features['race'].names
random.seed(42); np.random.seed(42)
perm = np.random.permutation(len(ff_tr))
va_idx = perm[:5000]

MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD  = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
Xs, ys, rs = [], [], []
for ii in va_idx:
    ex = ff_tr[int(ii)]
    a = int(ex['age']); y = 0 if a <= 1 else (1 if a == 2 else 2)
    im = np.array(ex['image'].convert('RGB'))
    im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA if max(im.shape[:2])>128 else cv2.INTER_LINEAR)
    Xs.append(np.transpose((im.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1)))
    ys.append(y); rs.append(r_names[int(ex['race'])])
X_va = np.stack(Xs); y_va = np.array(ys); r_va = np.array(rs)
print('Loaded internal FairFace-train val:', len(X_va), 'counts:', np.bincount(y_va).tolist())

# Also load chatty age/test ONLY for final honest reporting (never used to choose bias!)
WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)
zp = f'{WORK}/chatty-cv-test-v1.zip'
subprocess.run(['curl', '-L', '-sS', '-o', zp, 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'], check=True)
with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)
df_te = pd.read_csv(f'{WORK}/chatty-cv-test/data/age/test/labels.csv')
c2i = {'child':0,'teen':1,'adult':2}
y_te = np.array([c2i[c] for c in df_te['age_group'].values]); r_te = df_te['race'].values
Xt = []
for fid in df_te['id'].values:
    im = cv2.imread(f'{WORK}/chatty-cv-test/data/age/test/input/img/{fid}.jpg')
    rgb = cv2.cvtColor(cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA if max(im.shape[:2])>128 else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    Xt.append(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1)))
X_te = np.stack(Xt)

def run_z(path, X):
    s = ort.InferenceSession(path, providers=['CPUExecutionProvider']); n = s.get_inputs()[0].name
    o = np.concatenate([s.run(None, {n: X[i:i+32]})[0] for i in range(0, len(X), 32)])
    return (o - o.mean(1, keepdims=True)) / (o.std(1, keepdims=True) + 1e-6)

def ev(yt, yp, gr):
    recs = [float(recall_score(yt==i, yp==i, zero_division=0)) for i in range(3)]
    ba = sum(recs)/3.0
    gs = []
    for g in pd.unique(gr):
        if str(g) in ('Unknown','nan','None'): continue
        m = (gr==g)
        if m.sum()<30: continue
        gg = [float(recall_score(yt[m]==i, yp[m]==i, zero_division=0)) for i in range(3) if (yt[m]==i).sum()>0]
        if gg: gs.append(sum(gg)/len(gg))
    gap = (ba - min(gs)) if len(gs)>=2 else 0.0
    def lin(v, thr, tgt, hi=True):
        return (0.0 if v<thr else min(12.0, 6+4*(v-thr)/(tgt-thr))) if hi else (0.0 if v>thr else min(12.0, 6+4*(thr-v)/(thr-tgt)))
    pba = lin(ba, 0.68, 0.85, True)
    pts = 0.0 if pba<=0 else (pba + lin(recs[0],0.85,0.95) + lin(recs[1],0.40,0.70) + lin(recs[2],0.90,0.97) + lin(gap,0.05,0.02,False))/5.0
    return {'pts': round(pts,2), 'ba': round(ba,4), 'c': round(recs[0],4), 't': round(recs[1],4), 'a': round(recs[2],4), 'gap': round(gap,4)}

# NOTE: FairFace TRAIN includes age_v4_c's training set (v4_c saw all train), so report BOTH
# (1) val_bias from a+v4_c on va_idx, (2) simpler prior-matched child recall target (val-balanced), (3) pure un-peeked a+c!
za_va, za_te = run_z(f'{MOD}/age_v5_kd_a.onnx', X_va), run_z(f'{MOD}/age_v5_kd_a.onnx', X_te)
zc_va, zc_te = run_z(f'{MOD}/age_v5_kd_c.onnx', X_va), run_z(f'{MOD}/age_v5_kd_c.onnx', X_te)
zv_va, zv_te = run_z(f'{MOD}/age_v4_c.onnx',    X_va), run_z(f'{MOD}/age_v4_c.onnx',    X_te)

res = {}
for nm, lv, lt in [
    ('a+v4c', 0.5*(za_va+zv_va), 0.5*(za_te+zv_te)),
    ('a+c',   0.5*(za_va+zc_va), 0.5*(za_te+zc_te)),
]:
    print(f'\\n=== {nm} ===')
    print('  RAW VAL :', ev(y_va, lv.argmax(1), r_va))
    print('  RAW TEST:', ev(y_te, lt.argmax(1), r_te))
    # Search bias strictly on FairFace val (maximize task pts + ba - gap)
    best_b, best_o = [0.0, 0.0, 0.0], -1e9
    for bc in np.linspace(0.0, 0.65, 27):
        for bt in np.linspace(-0.20, 0.15, 15):
            b = np.array([bc, bt, 0.0], np.float32)
            e = ev(y_va, (lv + b).argmax(1), r_va)
            o = e['pts'] + 2.0*e['ba'] - 2.0*e['gap']
            if o > best_o: best_o, best_b = o, b.tolist()
    b_np = np.array(best_b, np.float32)
    print(f'  VAL-BEST BIAS {np.round(best_b,3).tolist()} -> VAL :', ev(y_va, (lv+b_np).argmax(1), r_va))
    print(f'  VAL-BEST BIAS {np.round(best_b,3).tolist()} -> TEST:', ev(y_te, (lt+b_np).argmax(1), r_te))
    # Also gentle pure-child shift grid (honest fixed candidates for reference!)
    for bc in [0.15, 0.25, 0.35, 0.45]:
        b = np.array([bc, 0.0, 0.0], np.float32)
        print(f'    shift c=+{bc:.2f} | VAL={ev(y_va,(lv+b).argmax(1),r_va)} | TEST={ev(y_te,(lt+b).argmax(1),r_te)}')
    res[nm] = {'best_bias': best_b, 'raw_test': ev(y_te, lt.argmax(1), r_te), 'valb_test': ev(y_te, (lt+b_np).argmax(1), r_te)}

json.dump(res, open(f'{OUT}/age_bias_res.json', 'w'), indent=2)
print('DONE!')
"""

cells = [md_cell("# 32. Honest `FairFace-train` Val Bias Calibration for `age_v5_kd_a + age_v4_c` (`2x mbv3s@128`)\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/32_age_honest_bias.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
