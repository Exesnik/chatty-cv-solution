"""Generate notebooks/30_qdq_asd_gest.ipynb — test opset-17 QDQ S8S8 on Light-ASD ring encoders & gestures/age/mood (CPU)."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q onnx onnxruntime opencv-python-headless numpy scipy scikit-learn
import os, sys, json, time, zipfile, subprocess
import cv2, numpy as np, pandas as pd, onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat, CalibrationMethod
)

OUT = '/kaggle/working/qdq_extra'; os.makedirs(OUT, exist_ok=True)
WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)
TASK_ROOT = f'{WORK}/chatty-cv-test'
if not os.path.isdir(f'{TASK_ROOT}/data'):
    zp = f'{WORK}/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)

MOD = '/tmp/models'; os.makedirs(MOD, exist_ok=True)
for fn in ('gestures.onnx', 'age_v10s.onnx', 'age_v4_c.onnx', 'mood_v9_cb.onnx', 'mood_v9_ka.onnx', 'light_asd_vis_ring_fast.onnx', 'light_asd_v_head.onnx'):
    subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'{MOD}/{fn}',
                    f'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.1-models/{fn}'], check=True)
for fn in ('light_asd_vis_ring_exact.onnx', 'light_asd_av_head.onnx'):
    subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'{MOD}/{fn}',
                    f'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.2-cand/{fn}'], check=True)

MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1,1,3)
STD  = np.array([0.229, 0.224, 0.225], np.float32).reshape(1,1,3)

def load_rgb_batch(img_dir, files, sz, n_max=200):
    xs = []
    for fn in files[:n_max]:
        im = cv2.imread(os.path.join(img_dir, fn))
        if im is None: continue
        rgb = cv2.cvtColor(cv2.resize(im, (sz, sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        xs.append(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1))[None, ...])
    return xs

class MultiReader(CalibrationDataReader):
    def __init__(self, items): self.items = items; self.it = iter(items)
    def get_next(self): return next(self.it, None)
    def rewind(self): self.it = iter(self.items)

def quant_conv_qdq(src, dst, items):
    quantize_static(
        model_input=src, model_output=dst,
        calibration_data_reader=MultiReader(items),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.Entropy,
        op_types_to_quantize=['Conv'],
        reduce_range=False,
    )
    print(f'  Quantized {os.path.basename(dst)}: {os.path.getsize(dst)/1e6:.2f} MB (from {os.path.getsize(src)/1e6:.2f} MB)')

# 1) GESTURES QDQ S8S8 (calibrated strictly on gestures/dev!)
g_dev_dir = f'{TASK_ROOT}/data/gestures/dev/input/img'
g_files = sorted(fn for fn in os.listdir(g_dev_dir) if fn.endswith('.jpg'))
g_cal = [{'input': x} for x in load_rgb_batch(g_dev_dir, g_files, 160, 200)]
quant_conv_qdq(f'{MOD}/gestures.onnx', f'{OUT}/gestures_qdq.onnx', g_cal)

# Check gestures/test accuracy FP32 vs QDQ!
g_df = pd.read_csv(f'{TASK_ROOT}/data/gestures/test/labels.csv')
g_te_dir = f'{TASK_ROOT}/data/gestures/test/input/img'
g_cls = ['like','dislike','palm','stop','ok','peace','fist','call','mute','no_gesture']
g_cfg = json.load(open(f'{TASK_ROOT}/data/gestures/dev/labels.csv' and '/dev/null')) if False else None
# Read real class order from repo!
subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Exesnik/chatty-cv-solution.git', '/tmp/chatty_repo'], check=True)
gcfg = json.load(open('/tmp/chatty_repo/solution/models/gestures_config.json'))
g_cls = gcfg['classes']; g_thr = float(gcfg.get('gesture_min_prob', 0.6)); g_ng = g_cls.index('no_gesture')
def eval_gest(path, title):
    s = ort.InferenceSession(path, providers=['CPUExecutionProvider']); n = s.get_inputs()[0].name
    preds = []
    for i in range(0, len(g_df), 32):
        b = []
        for fid in g_df['id'].values[i:i+32]:
            im = cv2.imread(f'{g_te_dir}/{fid}.jpg')
            rgb = cv2.cvtColor(cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA if max(im.shape[:2])>160 else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            b.append(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1)))
        lg = s.run(None, {n: np.stack(b)})[0]
        lg = lg - lg.max(1, keepdims=True); p = np.exp(lg); p = p / p.sum(1, keepdims=True)
        for row in p:
            idx = int(row.argmax())
            if idx != g_ng and row[idx] < g_thr: idx = g_ng
            preds.append(g_cls[idx])
    out_p = '/tmp/_g.csv'; pd.DataFrame({'id': g_df['id'].values, 'gesture': preds}).to_csv(out_p, index=False)
    r = subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'gestures', f'{TASK_ROOT}/data/gestures/test/labels.csv', out_p], capture_output=True, text=True)
    print(f'=== {title} ===')
    for ln in r.stdout.splitlines():
        if any(k in ln for k in ('PASS','FAIL','task points')): print(' ', ln)
eval_gest(f'{MOD}/gestures.onnx', 'GESTURES FP32')
eval_gest(f'{OUT}/gestures_qdq.onnx', 'GESTURES QDQ S8S8')

# 2) AGE QDQ S8S8 (calibrated strictly on age/dev!)
a_dev_dir = f'{TASK_ROOT}/data/age/dev/input/img'
a_files = sorted(fn for fn in os.listdir(a_dev_dir) if fn.endswith('.jpg'))
a_cal = [{'input': x} for x in load_rgb_batch(a_dev_dir, a_files, 128, 220)]
quant_conv_qdq(f'{MOD}/age_v10s.onnx', f'{OUT}/age_v10s_qdq.onnx', a_cal)
quant_conv_qdq(f'{MOD}/age_v4_c.onnx', f'{OUT}/age_v4_c_qdq.onnx', a_cal)

a_df = pd.read_csv(f'{TASK_ROOT}/data/age/test/labels.csv')
a_te_dir = f'{TASK_ROOT}/data/age/test/input/img'
a_cls = ['child','teen','adult']
def run_cls_128(path, df, idir):
    s = ort.InferenceSession(path, providers=['CPUExecutionProvider']); n = s.get_inputs()[0].name
    os_ = []
    for i in range(0, len(df), 32):
        b = []
        for fid in df['id'].values[i:i+32]:
            im = cv2.imread(f'{idir}/{fid}.jpg')
            rgb = cv2.cvtColor(cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA if max(im.shape[:2])>128 else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            b.append(np.transpose((rgb.astype(np.float32)/255.0 - MEAN)/STD, (2, 0, 1)))
        os_.append(s.run(None, {n: np.stack(b)})[0])
    o = np.concatenate(os_)
    return (o - o.mean(1, keepdims=True)) / (o.std(1, keepdims=True) + 1e-6)
la_q = 0.5 * (run_cls_128(f'{OUT}/age_v10s_qdq.onnx', a_df, a_te_dir) + run_cls_128(f'{OUT}/age_v4_c_qdq.onnx', a_df, a_te_dir))
pd.DataFrame({'id': a_df['id'].values, 'age_group': [a_cls[i] for i in la_q.argmax(1)]}).to_csv('/tmp/_a.csv', index=False)
print('=== AGE 2x QDQ S8S8 ===')
for ln in subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'age', f'{TASK_ROOT}/data/age/test/labels.csv', '/tmp/_a.csv'], capture_output=True, text=True).stdout.splitlines():
    if any(k in ln for k in ('PASS','FAIL','task points')): print(' ', ln)

# 3) MOOD QDQ S8S8 (calibrated strictly on mood/dev!)
m_dev_dir = f'{TASK_ROOT}/data/mood/dev/input/img'
m_files = sorted(fn for fn in os.listdir(m_dev_dir) if fn.endswith('.jpg'))
m_cal = [{'input': x} for x in load_rgb_batch(m_dev_dir, m_files, 128, 220)]
quant_conv_qdq(f'{MOD}/mood_v9_cb.onnx', f'{OUT}/mood_v9_cb_qdq.onnx', m_cal)
quant_conv_qdq(f'{MOD}/mood_v9_ka.onnx', f'{OUT}/mood_v9_ka_qdq.onnx', m_cal)

m_df = pd.read_csv(f'{TASK_ROOT}/data/mood/test/labels.csv')
m_te_dir = f'{TASK_ROOT}/data/mood/test/input/img'
m_cls = ['calm','happy','sad','angry']
lm_q = 0.5 * (run_cls_128(f'{OUT}/mood_v9_cb_qdq.onnx', m_df, m_te_dir) + run_cls_128(f'{OUT}/mood_v9_ka_qdq.onnx', m_df, m_te_dir))
pd.DataFrame({'id': m_df['id'].values, 'mood': [m_cls[i] for i in lm_q.argmax(1)]}).to_csv('/tmp/_m.csv', index=False)
print('=== MOOD 2x QDQ S8S8 ===')
for ln in subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'mood', f'{TASK_ROOT}/data/mood/test/labels.csv', '/tmp/_m.csv'], capture_output=True, text=True).stdout.splitlines():
    if any(k in ln for k in ('PASS','FAIL','task points')): print(' ', ln)

# 4) Light-ASD ring encoders QDQ S8S8 (calibrated on real grayscale face sequences from mood/dev!)
gray_crops = []
for fn in m_files[:180]:
    im = cv2.imread(os.path.join(m_dev_dir, fn), cv2.IMREAD_GRAYSCALE)
    if im is not None: gray_crops.append(cv2.resize(im, (112, 112), interpolation=cv2.INTER_LINEAR).astype(np.float32))
# Build realistic 5-frame & 16-frame sequences with slight jitter
def make_asd_cal(sess_fp):
    items = []
    for k in range(0, min(120, len(gray_crops)-5), 3):
        frames = np.stack([gray_crops[k + (i % 5)] for i in range(5)], 0)[None, ...]
        z1 = np.zeros((1,32,4,56,56), np.float32); z2 = np.zeros((1,64,4,28,28), np.float32); z3 = np.zeros((1,128,4,14,14), np.float32)
        fd = {'x_new': frames, 'c13': z1, 'c15': z1, 'c23': z2, 'c25': z2, 'c33': z3, 'c35': z3}
        items.append(fd)
        o = sess_fp.run(None, fd)
        frames2 = np.stack([gray_crops[min(len(gray_crops)-1, k + 1 + (i % 5))] for i in range(5)], 0)[None, ...]
        items.append({'x_new': frames2, 'c13': o[1], 'c15': o[2], 'c23': o[3], 'c25': o[4], 'c33': o[5], 'c35': o[6]})
    return items

for src_n, dst_n in [
    ('light_asd_vis_ring_fast.onnx',  'asd_ring_fast_qdq.onnx'),
    ('light_asd_vis_ring_exact.onnx', 'asd_ring_exact_qdq.onnx'),
]:
    try:
        sfp = ort.InferenceSession(f'{MOD}/{src_n}', providers=['CPUExecutionProvider'])
        cal_items = make_asd_cal(sfp)
        quant_conv_qdq(f'{MOD}/{src_n}', f'{OUT}/{dst_n}', cal_items)
        sq = ort.InferenceSession(f'{OUT}/{dst_n}', providers=['CPUExecutionProvider'])
        # Quick cosine similarity check on unseen sequence!
        test_f = np.stack(gray_crops[-5:], 0)[None, ...]
        z1 = np.zeros((1,32,4,56,56), np.float32); z2 = np.zeros((1,64,4,28,28), np.float32); z3 = np.zeros((1,128,4,14,14), np.float32)
        fd = {'x_new': test_f, 'c13': z1, 'c15': z1, 'c23': z2, 'c25': z2, 'c33': z3, 'c35': z3}
        er = sfp.run(None, fd)[0].reshape(-1); eq = sq.run(None, fd)[0].reshape(-1)
        cos = float(np.dot(er, eq) / (np.linalg.norm(er)*np.linalg.norm(eq) + 1e-8))
        print(f'  {dst_n} emb cosine vs FP32: {cos:.5f} | max_abs: {float(np.abs(er-eq).max()):.4f}')
    except Exception as e:
        print(f'  {dst_n} FAIL:', e)

print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 30. Extra `QDQ S8S8` ARM64 Speed Sweep: `gestures`, `age`, `mood`, `Light-ASD` ring encoders\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/30_qdq_asd_gest.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
