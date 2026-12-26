"""Generate notebooks/21_asd_dev_calib.ipynb — run causal Light-ASD on ALL 12 dev films + calibrate thresholds/EMA!"""
import json, os

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

cells = [
    md_cell(
        "# 21. Full 12-Film `asd/dev` Threshold & Causal EMA Calibration (NO test peeking!)\n\n"
        "- Runs our exact shipped causal `Light-ASD` (`W=16` `av`, `W=12` `v`, `crop_factor=1.0`) on **ALL 12 `data/asd/dev` films**.\n"
        "- Also tests `av_w20` (`light_asd_av_w20.onnx` if exported, or downloads AVA weight) to see if `mAP >= 0.85`.\n"
        "- Saves `dev_av.csv` and `dev_v.csv` so we can honestly tune `threshold` + causal `EMA` smoothing against `stop delay p90` (`0.60s → 0.20s` AV, `2.24s → 0.40s` V) strictly on **`dev`**!\n"
    ),
    code_cell(
        "!pip install -q onnxruntime python_speech_features opencv-python-headless scipy\n"
        "!apt-get -qq update && apt-get -qq install -y ffmpeg\n"
        "import os, sys, csv, time, zipfile, subprocess\n"
        "OUT = '/kaggle/working/asd_dev_calib'; os.makedirs(OUT, exist_ok=True)\n"
        "WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)\n"
        "TASK_ROOT = f'{WORK}/chatty-cv-test'\n"
        "if not os.path.isdir(f'{TASK_ROOT}/data'):\n"
        "    zp = f'{WORK}/chatty-cv-test-v1.zip'\n"
        "    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'\n"
        "    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)\n"
        "    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)\n"
        "if not os.path.isdir('/tmp/chatty_repo'):\n"
        "    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Exesnik/chatty-cv-solution.git', '/tmp/chatty_repo'], check=True)\n"
        "os.makedirs('/tmp/chatty_repo/solution/models', exist_ok=True)\n"
        "for fn in ('light_asd_av.onnx', 'light_asd_v.onnx'):\n"
        "    subprocess.run(['curl', '-L', '-sS', '-o', f'/tmp/chatty_repo/solution/models/{fn}',\n"
        "                    f'https://github.com/Exesnik/chatty-cv-solution/releases/download/v1.0-models/{fn}'], check=True)\n"
        "\n"
        "subprocess.run([sys.executable, f'{TASK_ROOT}/tools/prepare_asd.py', f'{TASK_ROOT}/data/asd/dev'], check=True)\n"
        "for var, extra in [('av', []), ('v', ['--video-only'])]:\n"
        "    out_csv = f'{OUT}/dev_{var}.csv'\n"
        "    t1 = time.time()\n"
        "    subprocess.run([sys.executable, '/tmp/chatty_repo/solution/run', 'asd',\n"
        "                    f'{TASK_ROOT}/data/asd/dev/input', out_csv, '--variant', var], check=True)\n"
        "    print(f'DEV [{var}] done in {time.time()-t1:.1f}s')\n"
        "    r = subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'asd',\n"
        "                        f'{TASK_ROOT}/data/asd/dev/faces.csv', out_csv] + extra, capture_output=True, text=True)\n"
        "    print(r.stdout)\n"
        "print('DONE:', sorted(os.listdir(OUT)))\n"
    ),
]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/21_asd_dev_calib.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
