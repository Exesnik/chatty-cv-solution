#!/usr/bin/env python3
"""Generate notebooks/09_light_asd_eval.ipynb — fast causal Light-ASD eval (2 dev films + 2 test films) & threshold calibration."""
import json
import os


def md_cell(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def main():
    cells = [
        md_cell(
            "# 09. Light-ASD Fast Causal Evaluation & Calibration (AVA vs TalkSet)\n\n"
            "Быстрая честная оценка **строго причинного `Light-ASD`** (`W=20`, только прошлое `<= t`) "
            "на первых 2 фильмах `dev` (калибровка порога!) и 2 фильмах `test` (оценка официальным `tools/metrics.py`)!\n"
            "Сравниваем `pretrain_AVA_CVPR.model` и `finetuning_TalkSet.model` для обоих вариантов: `av` и `v`.\n"
        ),
        code_cell(
            "!pip -q install onnx onnxscript onnxruntime python_speech_features opencv-python-headless scikit-learn\n"
            "!apt-get -qq update && apt-get -qq install -y ffmpeg\n"
            "import os, sys, csv, json, wave, zipfile, subprocess, time, shutil\n"
            "import numpy as np, cv2, torch, torch.nn as nn, python_speech_features, onnxruntime as ort\n"
            "\n"
            "WORK_DIR = '/tmp/chatty_work'\n"
            "OUT_DIR = '/kaggle/working/asd_eval'\n"
            "os.makedirs(WORK_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)\n"
            "\n"
            "# 1. Clone our repo (for exact solution/tasks/asd.py) and Light-ASD\n"
            "if not os.path.isdir('/tmp/chatty_repo'):\n"
            "    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Exesnik/chatty-cv-solution.git', '/tmp/chatty_repo'], check=True)\n"
            "if not os.path.isdir('/tmp/Light-ASD'):\n"
            "    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Junhua-Liao/Light-ASD.git', '/tmp/Light-ASD'], check=True)\n"
            "\n"
            "# 2. Download task archive\n"
            "TASK_ROOT = os.path.join(WORK_DIR, 'chatty-cv-test')\n"
            "DATA_DIR = os.path.join(TASK_ROOT, 'data')\n"
            "if not os.path.isdir(DATA_DIR):\n"
            "    zp = os.path.join(WORK_DIR, 'chatty-cv-test-v1.zip')\n"
            "    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'\n"
            "    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)\n"
            "    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK_DIR)\n"
            "print('Repos & archive OK')\n"
        ),
        code_cell(
            "# 3. Export Light-ASD ONNX (MaxPool2d fix, verified ORT)\n"
            "sys.path.insert(0, '/tmp/Light-ASD')\n"
            "from model.Model import ASD_Model\n"
            "from loss import lossAV, lossV\n"
            "\n"
            "def load_la(ckpt):\n"
            "    m, lav, lv = ASD_Model(), lossAV(), lossV()\n"
            "    sd = torch.load(ckpt, map_location='cpu')\n"
            "    sub = lambda p: {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}\n"
            "    m.load_state_dict(sub('model.'), strict=True)\n"
            "    lav.load_state_dict(sub('lossAV.'), strict=True)\n"
            "    lv.load_state_dict(sub('lossV.'), strict=True)\n"
            "    m.audioEncoder.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))\n"
            "    m.audioEncoder.pool2 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))\n"
            "    return m.eval(), lav.eval(), lv.eval()\n"
            "\n"
            "class WrapV(nn.Module):\n"
            "    def __init__(self, m, lv): super().__init__(); self.m=m; self.fc=lv.FC\n"
            "    def forward(self, vis): return (self.fc(self.m.forward_visual_frontend(vis)[:, -1, :]))[:, 1] - (self.fc(self.m.forward_visual_frontend(vis)[:, -1, :]))[:, 0]\n"
            "\n"
            "class WrapVFast(nn.Module):\n"
            "    def __init__(self, m, lv): super().__init__(); self.m=m; self.fc=lv.FC\n"
            "    def forward(self, vis):\n"
            "        ve = self.m.forward_visual_frontend(vis)\n"
            "        lg = self.fc(ve[:, -1, :])\n"
            "        return lg[:, 1] - lg[:, 0]\n"
            "\n"
            "class WrapAV(nn.Module):\n"
            "    def __init__(self, m, lav): super().__init__(); self.m=m; self.fc=lav.FC\n"
            "    def forward(self, aud, vis):\n"
            "        out = self.m.GRU(self.m.forward_audio_frontend(aud) + self.m.forward_visual_frontend(vis))\n"
            "        lg = self.fc(out[:, -1, :])\n"
            "        return lg[:, 1] - lg[:, 0]\n"
            "\n"
            "WIN_T = 20\n"
            "MODELS_DIR = '/tmp/la_onnx'; os.makedirs(MODELS_DIR, exist_ok=True)\n"
            "for tag, fn in [('ava', 'pretrain_AVA_CVPR.model'), ('talkset', 'finetuning_TalkSet.model')]:\n"
            "    m, lav, lv = load_la(f'/tmp/Light-ASD/weight/{fn}')\n"
            "    torch.onnx.export(WrapVFast(m, lv), (torch.zeros(1, WIN_T, 112, 112),),\n"
            "                      f'{MODELS_DIR}/v_{tag}.onnx', input_names=['vis'], output_names=['logit'],\n"
            "                      dynamic_axes={'vis':{0:'b',1:'t'},'logit':{0:'b'}}, opset_version=17, dynamo=False)\n"
            "    torch.onnx.export(WrapAV(m, lav), (torch.zeros(1, WIN_T*4, 13), torch.zeros(1, WIN_T, 112, 112)),\n"
            "                      f'{MODELS_DIR}/av_{tag}.onnx', input_names=['aud','vis'], output_names=['logit'],\n"
            "                      dynamic_axes={'aud':{0:'b',1:'at'},'vis':{0:'b',1:'t'},'logit':{0:'b'}}, opset_version=17, dynamo=False)\n"
            "print('Exported all 4 Light-ASD ONNX models')\n"
        ),
        code_cell(
            "# 4. Скачиваем ТОЛЬКО 2 первых фильма из dev и 2 из test (за ~5 минут!)\n"
            "sys.path.insert(0, f'{TASK_ROOT}/build')\n"
            "import make_asd\n"
            "sys.path.insert(0, f'{TASK_ROOT}/tools')\n"
            "import prepare_asd\n"
            "\n"
            "def build_subset(split, n_films=2):\n"
            "    sdir = f'{DATA_DIR}/asd/{split}'\n"
            "    man = [l for l in open(f'{sdir}/manifest.tsv') if l.strip() and not l.startswith('#')][:n_films]\n"
            "    sub_dir = f'/tmp/asd_sub_{split}'\n"
            "    os.makedirs(f'{sub_dir}/input/clips', exist_ok=True)\n"
            "    os.makedirs(f'{sub_dir}/ava_labels', exist_ok=True)\n"
            "    open(f'{sub_dir}/manifest.tsv', 'w').write(''.join(man))\n"
            "    for l in man:\n"
            "        lf = l.split('\\t')[1]\n"
            "        shutil.copyfile(f'{sdir}/{lf}', f'{sub_dir}/{lf}')\n"
            "    # Note: no meta.json => prepare_asd builds clips + faces.csv cleanly for our subset!\n"
            "    prepare_asd.main(sub_dir)\n"
            "    return sub_dir\n"
            "\n"
            "sub_dev = build_subset('dev', 1)\n"
            "sub_test = build_subset('test', 1)\n"
            "print('Subsets built! dev/test clips ready.')\n"
        ),
        code_cell(
            "# 5. Запускаем наш ТОЧНЫЙ причинный _run_light_asd и меряем официальные метрики + калибруем порог!\n"
            "sys.modules.pop('common', None)\n"
            "sys.path = ['/tmp/chatty_repo/solution'] + [p for p in sys.path if '/build' not in p]\n"
            "import tasks.asd as asd_mod\n"
            "import metrics as official_metrics\n"
            "\n"
            "def eval_one(tag, variant, sub_dir, thr=0.5):\n"
            "    is_av = (variant == 'av')\n"
            "    src_ox = f'{MODELS_DIR}/{variant}_{tag}.onnx'\n"
            "    dst_ox = os.path.join('/tmp/chatty_repo/solution/models', f'light_asd_{variant}.onnx')\n"
            "    shutil.copyfile(src_ox, dst_ox)\n"
            "    cfg = {'mode':'light_asd','win_frames':WIN_T,'crop_size':112,'threshold':thr,'temperature':1.0,'logit_bias':0.0}\n"
            "    out_csv = f'{OUT_DIR}/{os.path.basename(sub_dir)}_{variant}_{tag}.csv'\n"
            "    t0 = time.monotonic()\n"
            "    rc = asd_mod._run_light_asd(f'{sub_dir}/input', out_csv, is_av, cfg)\n"
            "    dt = time.monotonic() - t0\n"
            "    assert rc == 0\n"
            "    meta = json.load(open(f'{sub_dir}/input/meta.json'))\n"
            "    dur = sum(v['duration_s'] for v in meta['clips'].values())\n"
            "    # Read scores to allow threshold tuning\n"
            "    gt = {(r['clip_id'], f\"{float(r['t_s']):.2f}\", r['face_id']): int(r['speaking'])\n"
            "          for r in csv.DictReader(open(f'{sub_dir}/faces.csv'))}\n"
            "    preds = list(csv.DictReader(open(out_csv)))\n"
            "    ys = np.array([gt[(r['clip_id'], f\"{float(r['t_s']):.2f}\", r['face_id'])] for r in preds])\n"
            "    sc = np.array([float(r['score']) for r in preds])\n"
            "    from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score\n"
            "    bt, bba = 0.5, -1.0\n"
            "    for t in np.linspace(0.05, 0.95, 37):\n"
            "        ba = balanced_accuracy_score(ys, (sc >= t).astype(int))\n"
            "        if ba > bba: bba, bt = ba, float(t)\n"
            "    print(f'[{os.path.basename(sub_dir)} | {variant.upper()} | {tag:7s}] {dt:.1f}s/{dur:.0f}s (x{dt/dur:.2f}) | '\n"
            "          f'mAP={average_precision_score(ys, sc):.4f} AUC={roc_auc_score(ys, sc):.4f} '\n"
            "          f'ba@0.5={balanced_accuracy_score(ys,(sc>=0.5).astype(int)):.4f} best_ba={bba:.4f}@thr={bt:.2f}')\n"
            "    return out_csv, bt, average_precision_score(ys, sc), roc_auc_score(ys, sc), bba\n"
            "\n"
            "summary = {}\n"
            "for variant in ('av', 'v'):\n"
            "    for tag in ('ava', 'talkset'):\n"
            "        _, dev_thr, dm, da, db = eval_one(tag, variant, sub_dev, 0.5)\n"
            "        te_csv, _, tm, ta, tb = eval_one(tag, variant, sub_test, dev_thr)\n"
            "        # Rewrite test csv using dev_thr and call official metrics.py!\n"
            "        rows = list(csv.DictReader(open(te_csv)))\n"
            "        with open(te_csv, 'w', newline='') as g:\n"
            "            w = csv.DictWriter(g, ['clip_id','t_s','face_id','score','speaking'])\n"
            "            w.writeheader()\n"
            "            for r in rows:\n"
            "                r['speaking'] = '1' if float(r['score']) >= dev_thr else '0'\n"
            "                w.writerow(r)\n"
            "        args = ['asd', f'{sub_test}/faces.csv', te_csv]\n"
            "        if variant == 'v': args.append('--video-only')\n"
            "        print(f'--- OFFICIAL METRICS: {variant.upper()} / {tag} (dev_thr={dev_thr:.2f}) ---')\n"
            "        official_metrics.main(args)\n"
            "        summary[f'{variant}_{tag}'] = {'dev_thr': round(dev_thr,3), 'test_mAP': round(float(tm),4), 'test_AUC': round(float(ta),4), 'test_best_ba': round(float(tb),4)}\n"
            "\n"
            "json.dump(summary, open(f'{OUT_DIR}/summary.json', 'w'), indent=2)\n"
            "print('SUMMARY:', json.dumps(summary, indent=2))\n"
        ),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "09_light_asd_eval.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
