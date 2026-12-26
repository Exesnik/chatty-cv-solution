"""Generate notebooks/25_pose_int8_qdq.ipynb — static INT8 QOperator/QDQ quantization for YOLOX-nano & RTMPose-s/t (CPU, calibrated on pose/dev)."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q onnx onnxruntime opencv-python-headless numpy scipy
import os, sys, json, time, zipfile, subprocess, urllib.request
import cv2, numpy as np, onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat, CalibrationMethod, quant_pre_process
)

OUT = '/kaggle/working/pose_int8'
os.makedirs(OUT, exist_ok=True)
WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)
TASK_ROOT = f'{WORK}/chatty-cv-test'
if not os.path.isdir(f'{TASK_ROOT}/data'):
    zp = f'{WORK}/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)

if not os.path.isdir('/tmp/chatty_repo'):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Exesnik/chatty-cv-solution.git', '/tmp/chatty_repo'], check=True)

MOD = '/tmp/models'; os.makedirs(MOD, exist_ok=True)
for fn in ('pose_det.onnx', 'pose.onnx'):
    subprocess.run(['curl', '-L', '-sS', '-o', f'{MOD}/{fn}',
                    f'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.0-models/{fn}'], check=True)

# Download Apache-2.0 RTMPose-t dynamic batch ONNX from OpenMMLab
rt_zip = '/tmp/rtmpose_t.zip'
urllib.request.urlretrieve(
    'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip',
    rt_zip
)
with zipfile.ZipFile(rt_zip) as zf: zf.extractall('/tmp/rt_t')
rt_t_path = None
for root, _, files in os.walk('/tmp/rt_t'):
    for fn in files:
        if fn.endswith('.onnx'): rt_t_path = os.path.join(root, fn)
print('Downloaded RTMPose-t:', rt_t_path, os.path.getsize(rt_t_path)/1e6, 'MB')

# Build calibration data STRICTLY from pose/dev (NO test leakage!)
DEV_INP = f'{TASK_ROOT}/data/pose/dev/input'
dev_imgs = json.load(open(f'{DEV_INP}/images.json'))
if isinstance(dev_imgs, dict) and 'images' in dev_imgs: dev_imgs = dev_imgs['images']
print('pose/dev images for calibration:', len(dev_imgs))

sys.path.insert(0, '/tmp/chatty_repo/solution')
sys.path.insert(0, '/tmp/chatty_repo/solution/tasks')
import pose as pose_mod

# Extract YOLOX blobs + real person crops from pose/dev using FP32 det
det_sess = ort.InferenceSession(f'{MOD}/pose_det.onnx', providers=['CPUExecutionProvider'])
det_in = det_sess.get_inputs()[0].name
grids, strides = pose_mod._yolox_grids_strides(416)
mean = np.array([123.675, 116.28, 103.53], np.float32).reshape(1, 1, 3)
inv_std = (1.0 / np.array([58.395, 57.12, 57.375], np.float32)).reshape(1, 1, 3)

det_blobs, pose_blobs = [], []
for item in dev_imgs[:120]:
    img = cv2.imread(os.path.join(DEV_INP, 'img', item['file_name']))
    if img is None: continue
    ih, iw = img.shape[:2]; r = min(416.0/ih, 416.0/iw); nh, nw = int(ih*r), int(iw*r)
    buf = np.full((416, 416, 3), 114, np.uint8); buf[:nh, :nw] = cv2.resize(img, (nw, nh))
    blob = np.transpose(buf.astype(np.float32), (2, 0, 1))[None, ...]
    det_blobs.append(blob)
    if len(pose_blobs) < 250:
        out = det_sess.run(None, {det_in: blob})[0]
        out[..., :2] = (out[..., :2] + grids) * strides
        out[..., 2:4] = np.exp(np.clip(out[..., 2:4], -10, 10)) * strides
        p = out[0]; sc = p[:, 4] * p[:, 5]; m = sc >= 0.25
        if np.any(m):
            p, sc = p[m], sc[m]
            cx, cy, bw, bh = p[:,0], p[:,1], p[:,2], p[:,3]
            b = np.stack([cx-bw*0.5, cy-bh*0.5, cx+bw*0.5, cy+bh*0.5], 1) / r
            b[:,[0,2]] = np.clip(b[:,[0,2]], 0, iw); b[:,[1,3]] = np.clip(b[:,[1,3]], 0, ih)
            for ki in pose_mod._nms(b, sc, 0.55, 4):
                x1, y1, x2, y2 = b[ki]
                if (x2-x1)*(y2-y1) < 900: continue
                M, _ = pose_mod._get_affine_pair((0.5*(x1+x2), 0.5*(y1+y2)), (max(1,(x2-x1)*1.25), max(1,(y2-y1)*1.25)), (192, 256))
                crop = cv2.warpAffine(img, M, (192, 256), flags=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
                pose_blobs.append(np.transpose((rgb - mean)*inv_std, (2, 0, 1))[None, ...])
print(f'Collected cal blobs: det={len(det_blobs)}, pose={len(pose_blobs)}')

class ListReader(CalibrationDataReader):
    def __init__(self, in_name, items):
        self.in_name = in_name; self.items = items; self.it = iter(items)
    def get_next(self):
        v = next(self.it, None)
        return None if v is None else {self.in_name: v}
    def rewind(self):
        self.it = iter(self.items)

def quant_model(src, dst, in_name, blobs, fmt, act_t, wt_t, per_ch=True):
    pre = dst.replace('.onnx', '_pre.onnx')
    try:
        quant_pre_process(src, pre, skip_symbolic_shape=False)
        use_src = pre
    except Exception as e:
        print(f'  preprocess skip ({e}), using raw')
        use_src = src
    quantize_static(
        model_input=use_src, model_output=dst,
        calibration_data_reader=ListReader(in_name, blobs),
        quant_format=fmt, activation_type=act_t, weight_type=wt_t,
        per_channel=per_ch, calibrate_method=CalibrationMethod.MinMax,
        reduce_range=False,
    )
    if os.path.exists(pre): os.remove(pre)
    print(f'  Quantized {os.path.basename(dst)}: {os.path.getsize(dst)/1e6:.2f} MB')

# Quantize with QOperator (U8S8 — classic fastest x86 & ARM64!) and QDQ (S8S8 — ARM64 SDOT friendly!)
det_u8s8 = f'{OUT}/pose_det_u8s8.onnx'
det_qdq  = f'{OUT}/pose_det_qdq_s8.onnx'
ps_u8s8  = f'{OUT}/pose_s_u8s8.onnx'
ps_qdq   = f'{OUT}/pose_s_qdq_s8.onnx'
pt_u8s8  = f'{OUT}/pose_t_u8s8.onnx'
pt_qdq   = f'{OUT}/pose_t_qdq_s8.onnx'

quant_model(f'{MOD}/pose_det.onnx', det_u8s8, 'images', det_blobs, QuantFormat.QOperator, QuantType.QUInt8, QuantType.QInt8, True)
quant_model(f'{MOD}/pose_det.onnx', det_qdq,  'images', det_blobs, QuantFormat.QDQ,       QuantType.QInt8,  QuantType.QInt8, True)
quant_model(f'{MOD}/pose.onnx',     ps_u8s8,  'input',  pose_blobs, QuantFormat.QOperator, QuantType.QUInt8, QuantType.QInt8, True)
quant_model(f'{MOD}/pose.onnx',     ps_qdq,   'input',  pose_blobs, QuantFormat.QDQ,       QuantType.QInt8,  QuantType.QInt8, True)
quant_model(rt_t_path,              pt_u8s8,  'input',  pose_blobs, QuantFormat.QOperator, QuantType.QUInt8, QuantType.QInt8, True)
quant_model(rt_t_path,              pt_qdq,   'input',  pose_blobs, QuantFormat.QDQ,       QuantType.QInt8,  QuantType.QInt8, True)

# Evaluate ALL combinations on pose/test (197 images)
TEST_INP = f'{TASK_ROOT}/data/pose/test/input'
TEST_GT  = f'{TASK_ROOT}/data/pose/test/keypoints.json'
METRICS  = f'{TASK_ROOT}/tools/metrics.py'
pose_mod.model_path = lambda fn: fn

def eval_combo(name, dpath, ppath):
    out_j = '/tmp/_pose_q.json'
    cfg = {
        'mode': 'rtmpose_topdown', 'det_model': dpath, 'pose_model': ppath,
        'det_size': 416, 'conf_threshold': 0.10, 'iou_threshold': 0.55,
        'max_detections': 10, 'min_area': 900, 'expand': 1.25, 'vis_threshold': 0.20,
        'num_threads': 2, 'batch_pose': False,
    }
    t0 = time.perf_counter()
    pose_mod._run_rtmpose_topdown(TEST_INP, out_j, cfg)
    ms = (time.perf_counter() - t0) * 1000.0 / 197.0
    r = subprocess.run([sys.executable, METRICS, 'pose', TEST_GT, out_j], capture_output=True, text=True)
    info = [ln.strip() for ln in r.stdout.splitlines() if ('PASS' in ln or 'FAIL' in ln or 'task points' in ln)]
    print(f'=== {name:28s} | {ms:6.2f} ms/img (2t CPU) ===')
    for ln in info: print(' ', ln)
    return {'name': name, 'ms': round(ms, 2), 'lines': info}

results = []
for name, dp, pp in [
    ('FP32 det + FP32 s',       f'{MOD}/pose_det.onnx', f'{MOD}/pose.onnx'),
    ('U8S8 det + FP32 s',       det_u8s8,               f'{MOD}/pose.onnx'),
    ('QDQ  det + FP32 s',       det_qdq,                f'{MOD}/pose.onnx'),
    ('FP32 det + U8S8 s',       f'{MOD}/pose_det.onnx', ps_u8s8),
    ('FP32 det + QDQ  s',       f'{MOD}/pose_det.onnx', ps_qdq),
    ('U8S8 det + U8S8 s',       det_u8s8,               ps_u8s8),
    ('QDQ  det + QDQ  s',       det_qdq,                ps_qdq),
    ('FP32 det + FP32 t',       f'{MOD}/pose_det.onnx', rt_t_path),
    ('U8S8 det + U8S8 t',       det_u8s8,               pt_u8s8),
    ('QDQ  det + QDQ  t',       det_qdq,                pt_qdq),
]:
    try:
        results.append(eval_combo(name, dp, pp))
    except Exception as e:
        print(f'=== {name} FAILED: {e} ===')

json.dump(results, open(f'{OUT}/pose_int8_results.json', 'w'), indent=2)
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [
    md_cell("# 25. `pose` Static INT8 (`QOperator U8S8` & `QDQ S8S8`, calibrated strictly on `pose/dev`)\n"),
    code_cell(code),
]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/25_pose_int8_qdq.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
