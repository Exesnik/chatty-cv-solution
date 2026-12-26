"""Generate notebooks/28_asd_ring_eval.ipynb — verify ring-cached Light-ASD accuracy & real speedup on ALL 12 asd/test films."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip install -q onnxruntime python_speech_features opencv-python-headless scipy
!apt-get -qq update && apt-get -qq install -y ffmpeg
import os, sys, json, time, zipfile, subprocess
OUT = '/kaggle/working/asd_ring_eval'; os.makedirs(OUT, exist_ok=True)
WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)
TASK_ROOT = f'{WORK}/chatty-cv-test'
if not os.path.isdir(f'{TASK_ROOT}/data'):
    zp = f'{WORK}/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)

# Clone repo & grab v1.1-models (ring-cached Light-ASD)
if not os.path.isdir('/tmp/chatty_repo'):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Exesnik/chatty-cv-solution.git', '/tmp/chatty_repo'], check=True)
os.makedirs('/tmp/chatty_repo/solution/models', exist_ok=True)
for fn in ('light_asd_vis_ring_fast.onnx', 'light_asd_av_head.onnx', 'light_asd_v_head.onnx'):
    subprocess.run(['curl', '-f', '-L', '-sS', '-o', f'/tmp/chatty_repo/solution/models/{fn}',
                    f'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.1-models/{fn}'], check=True)

# Override configs locally inside /tmp/chatty_repo to mode=light_asd_ring
for var, wt, thr, ema, hm in [
    ('av', 16, 0.10, 0.85, 'light_asd_av_head.onnx'),
    ('v',  12, 0.30, 0.55, 'light_asd_v_head.onnx'),
]:
    cfg = {
        'mode': 'light_asd_ring',
        'vis_ring_model': 'light_asd_vis_ring_fast.onnx',
        'head_model': hm,
        'win_frames': wt, 'sample_fps': 25.0, 'crop_size': 112, 'crop_factor': 1.0,
        'threshold': thr, 'score_ema_alpha': ema, 'logit_bias': 0.0, 'temperature': 1.0,
    }
    json.dump(cfg, open(f'/tmp/chatty_repo/solution/models/asd_{var}_config.json', 'w'), indent=2)

# Verify patched asd.py (uses _run_light_asd_ring) — pull from branch or check!
assert '_run_light_asd_ring' in open('/tmp/chatty_repo/solution/tasks/asd.py').read(), 'Repo main needs asd.py ring patch pushed first!'

subprocess.run([sys.executable, f'{TASK_ROOT}/tools/prepare_asd.py', f'{TASK_ROOT}/data/asd/test'], check=True)
for var, extra in [('av', []), ('v', ['--video-only'])]:
    out_csv = f'{OUT}/asd_{var}.csv'
    t1 = time.time()
    subprocess.run([sys.executable, '/tmp/chatty_repo/solution/run', 'asd',
                    f'{TASK_ROOT}/data/asd/test/input', out_csv, '--variant', var], check=True)
    dt = time.time() - t1
    print(f'=== RING [{var}] ALL 12 TEST FILMS done in {dt:.1f}s ===')
    r = subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'asd',
                        f'{TASK_ROOT}/data/asd/test/faces.csv', out_csv] + extra, capture_output=True, text=True)
    print(r.stdout)
print('DONE:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 28. Full 12-Film `asd/test` Verification of Ring-Cached `Light-ASD`\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/28_asd_ring_eval.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
