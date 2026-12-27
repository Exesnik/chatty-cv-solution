"""Generate notebooks/31_asd_qdq_eval.ipynb — verify 0.61 MB QDQ S8S8 Light-ASD ring encoders on ALL 12 asd/test films."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q onnxruntime python_speech_features opencv-python-headless scipy
!apt-get -qq update && apt-get -qq install -y ffmpeg
import os, sys, json, time, zipfile, subprocess
OUT = '/kaggle/working/asd_qdq_eval'; os.makedirs(OUT, exist_ok=True)
WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)
TASK_ROOT = f'{WORK}/chatty-cv-test'
if not os.path.isdir(f'{TASK_ROOT}/data'):
    zp = f'{WORK}/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)

if not os.path.isdir('/tmp/chatty_repo'):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Exesnik/chatty-cv-solution.git', '/tmp/chatty_repo'], check=True)
os.makedirs('/tmp/chatty_repo/solution/models', exist_ok=True)
for fn in ('asd_ring_fast_qdq.onnx', 'asd_ring_exact_qdq.onnx', 'light_asd_av_head.onnx'):
    subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'/tmp/chatty_repo/solution/models/{fn}',
                    f'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.2-cand/{fn}'], check=True)
subprocess.run(['curl', '-f', '-L', '-sS', '-o', '/tmp/chatty_repo/solution/models/light_asd_v_head.onnx',
                'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.1-models/light_asd_v_head.onnx'], check=True)

# AV W=25 QDQ exact ring (dev-optimal thr=0.11, ema=0.85)
json.dump({
    'mode': 'light_asd_ring',
    'vis_ring_model': 'asd_ring_exact_qdq.onnx',
    'head_model': 'light_asd_av_head.onnx',
    'ring_exact': True, 'win_frames': 25, 'sample_fps': 25.0,
    'crop_size': 112, 'crop_factor': 1.0,
    'threshold': 0.11, 'score_ema_alpha': 0.85, 'logit_bias': 0.0, 'temperature': 1.0,
}, open('/tmp/chatty_repo/solution/models/asd_av_config.json', 'w'), indent=2)

# V W=12 QDQ fast ring (dev-optimal thr=0.30, ema=0.55)
json.dump({
    'mode': 'light_asd_ring',
    'vis_ring_model': 'asd_ring_fast_qdq.onnx',
    'head_model': 'light_asd_v_head.onnx',
    'ring_exact': False, 'win_frames': 12, 'sample_fps': 25.0,
    'crop_size': 112, 'crop_factor': 1.0,
    'threshold': 0.30, 'score_ema_alpha': 0.55, 'logit_bias': 0.0, 'temperature': 1.0,
}, open('/tmp/chatty_repo/solution/models/asd_v_config.json', 'w'), indent=2)

subprocess.run([sys.executable, f'{TASK_ROOT}/tools/prepare_asd.py', f'{TASK_ROOT}/data/asd/test'], check=True)
for var, extra in [('av', []), ('v', ['--video-only'])]:
    out_csv = f'{OUT}/asd_{var}_qdq.csv'
    t1 = time.time()
    subprocess.run([sys.executable, '/tmp/chatty_repo/solution/run', 'asd',
                    f'{TASK_ROOT}/data/asd/test/input', out_csv, '--variant', var], check=True)
    print(f'=== QDQ [{var}] ALL 12 TEST FILMS done in {time.time()-t1:.1f}s ===')
    r = subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'asd',
                        f'{TASK_ROOT}/data/asd/test/faces.csv', out_csv] + extra, capture_output=True, text=True)
    print(r.stdout)
print('DONE:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 31. Full 12-Film `asd/test` Verification of `0.61 MB` `QDQ S8S8` `Light-ASD` Ring Encoders\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/31_asd_qdq_eval.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
