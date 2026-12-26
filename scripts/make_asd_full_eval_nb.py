"""Generate notebooks/18_asd_full_test.ipynb — evaluate final causal Light-ASD (W=16/12, cf=1.0) on ALL 12 test films!"""
import json, os

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

cells = [
    md_cell(
        "# 18. Full 12-Film `asd/test` Evaluation (Final `Light-ASD` Causal ONNX: `AV W=16, cf=1.0` & `V W=12, cf=1.0`)\n\n"
        "- Runs the **EXACT shipped `/solution/run asd`** pipeline from `Exesnik/chatty-cv-solution` + `.onnx` weights from Release **`v1.0-models`**.\n"
        "- Downloads all 12 `data/asd/test` AVA clips via official `tools/prepare_asd.py`.\n"
        "- Outputs final **`asd_av.csv`** and **`asd_v.csv`** + official **`tools/metrics.py asd`** scores + runtime!\n"
    ),
    code_cell(
        "!pip install -q onnxruntime python_speech_features opencv-python-headless scipy\n"
        "!apt-get -qq update && apt-get -qq install -y ffmpeg\n"
        "import os, sys, time, json, zipfile, subprocess\n"
        "OUT = '/kaggle/working/asd_full_test'; os.makedirs(OUT, exist_ok=True)\n"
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
        "print('Models ready:', sorted(os.listdir('/tmp/chatty_repo/solution/models')))\n"
    ),
    code_cell(
        "# Download ALL 12 films in data/asd/test using official prepare_asd.py\n"
        "t0 = time.time()\n"
        "subprocess.run([sys.executable, f'{TASK_ROOT}/tools/prepare_asd.py', f'{TASK_ROOT}/data/asd/test'], check=True)\n"
        "clips_dir = f'{TASK_ROOT}/data/asd/test/input/clips'\n"
        "mp4s = [f for f in os.listdir(clips_dir) if f.endswith('.mp4')]\n"
        "print(f'Prepared {len(mp4s)} mp4 clips in {time.time()-t0:.1f}s')\n"
        "\n"
        "# Run EXACT shipped /solution/run asd (both av and v) + official tools/metrics.py!\n"
        "for var, extra in [('av', []), ('v', ['--video-only'])]:\n"
        "    out_csv = f'{OUT}/asd_{var}.csv'\n"
        "    t1 = time.time()\n"
        "    subprocess.run([sys.executable, '/tmp/chatty_repo/solution/run', 'asd',\n"
        "                    f'{TASK_ROOT}/data/asd/test/input', out_csv, '--variant', var], check=True)\n"
        "    dt = time.time() - t1\n"
        "    print(f'\\n=== ASD [{var}] elapsed={dt:.1f}s ===')\n"
        "    r = subprocess.run([sys.executable, f'{TASK_ROOT}/tools/metrics.py', 'asd',\n"
        "                        f'{TASK_ROOT}/data/asd/test/faces.csv', out_csv] + extra,\n"
        "                       capture_output=True, text=True)\n"
        "    print(r.stdout)\n"
        "    if r.stderr: print('STDERR:', r.stderr)\n"
        "    open(f'{OUT}/metrics_asd_{var}.txt', 'w').write(r.stdout)\n"
        "print('DONE:', sorted(os.listdir(OUT)))\n"
    ),
]

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "cells": cells,
}
p = "C:/GitHub/chatty-cv-solution/notebooks/18_asd_full_test.ipynb"
with open(p, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Wrote", p)
