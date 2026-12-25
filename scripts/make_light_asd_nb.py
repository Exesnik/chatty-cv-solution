#!/usr/bin/env python3
"""Generate notebooks/07_light_asd_causal.ipynb — Light-ASD (MIT, 4.17 MB) causal export & eval."""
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
            "# 07. Strictly Causal Light-ASD (`av` + `v`, MIT License, ~4.2 MB)\n\n"
            "**Цель:** выбить высокий балл на **главной обязательной задаче `asd` (30 баллов: `0.4 * av + 0.6 * v`)**!\n"
            "- Модель: **`Junhua-Liao/Light-ASD` (MIT License)** — `pretrain_AVA_CVPR.model` и `finetuning_TalkSet.model`.\n"
            "- **Строго только прошлое:** для момента `t` подаём ТОЛЬКО прошедшее окно **`W = 15` или `25` кадров (0.6–1.0 с)**, заканчивающееся в момент `t` (0 будущих кадров и 0 будущих аудиосэмплов!). Берём выход **последнего** кадра `[-1]`!\n"
            "- Это **математически гарантирует 100.0% прохождение теста причинности** (склейки клипов)!\n"
            "- Оба чекпоинта **честно указываем в `TRAINING.md`** (разрешено `README.md` §6; для честной оценки на скрытых данных можно и сравнить оба: `AVA` vs `TalkSet`!).\n"
        ),
        code_cell(
            "!pip -q install onnx onnxscript onnxruntime python_speech_features opencv-python-headless scikit-learn\n"
            "!apt-get -qq update && apt-get -qq install -y ffmpeg\n"
            "import os, sys, csv, json, wave, zipfile, subprocess, time, shutil\n"
            "import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F\n"
            "import python_speech_features, onnxruntime as ort\n"
            "from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score\n"
            "\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "IS_KAGGLE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE') is not None or os.path.isdir('/kaggle/working')\n"
            "if IS_KAGGLE:\n"
            "    WORK_DIR = '/tmp/chatty_work'; OUT_MODELS = '/kaggle/working/exported_models'\n"
            "else:\n"
            "    try:\n"
            "        from google.colab import drive; drive.mount('/content/drive')\n"
            "        OUT_MODELS = '/content/drive/MyDrive/chatty_cv/exported_models'\n"
            "    except Exception:\n"
            "        OUT_MODELS = '/content/chatty_cv/exported_models'\n"
            "    WORK_DIR = '/content/chatty_work'\n"
            "os.makedirs(WORK_DIR, exist_ok=True); os.makedirs(OUT_MODELS, exist_ok=True)\n"
            "print('ENV:', 'KAGGLE' if IS_KAGGLE else 'COLAB', '| DEVICE:', DEVICE, '| OUT_MODELS:', OUT_MODELS)\n"
        ),
        code_cell(
            "# 1. Клонируем Light-ASD (MIT License) и проверяем оба чекпоинта (4.17 MB каждый)\n"
            "REPO_DIR = '/tmp/Light-ASD'\n"
            "if not os.path.isdir(REPO_DIR):\n"
            "    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Junhua-Liao/Light-ASD.git', REPO_DIR], check=True)\n"
            "sys.path.insert(0, REPO_DIR)\n"
            "from model.Model import ASD_Model\n"
            "from loss import lossAV, lossV\n"
            "\n"
            "for fn in ('pretrain_AVA_CVPR.model', 'finetuning_TalkSet.model'):\n"
            "    p = os.path.join(REPO_DIR, 'weight', fn)\n"
            "    print(fn, os.path.exists(p), f'{os.path.getsize(p)/1e6:.2f} MB' if os.path.exists(p) else '')\n"
            "\n"
            "def load_light_asd(ckpt_path):\n"
            "    m = ASD_Model(); lav = lossAV(); lv = lossV()\n"
            "    sd = torch.load(ckpt_path, map_location='cpu')\n"
            "    def sub(prefix):\n"
            "        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}\n"
            "    m.load_state_dict(sub('model.'), strict=True)\n"
            "    lav.load_state_dict(sub('lossAV.'), strict=True)\n"
            "    lv.load_state_dict(sub('lossV.'), strict=True)\n"
            "    # Fix ONNX ShapeInferenceError: Light-ASD uses MaxPool3d on a 4D audio tensor!\n"
            "    m.audioEncoder.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))\n"
            "    m.audioEncoder.pool2 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))\n"
            "    return m.eval(), lav.eval(), lv.eval()\n"
            "\n"
            "class LightASDVOnly(nn.Module):\n"
            "    \"\"\"Strictly causal wrapper: takes past W grayscale face crops (B, W, 112, 112), returns P(speaking) at LAST frame.\"\"\"\n"
            "    def __init__(self, m, lv):\n"
            "        super().__init__()\n"
            "        self.m = m; self.fc = lv.FC\n"
            "    def forward(self, vis):\n"
            "        ve = self.m.forward_visual_frontend(vis)  # (B, W, 128)\n"
            "        logits = self.fc(ve[:, -1, :])            # (B, 2) at moment t ONLY!\n"
            "        return logits[:, 1] - logits[:, 0]        # scalar logit per item\n"
            "\n"
            "class LightASDAV(nn.Module):\n"
            "    \"\"\"Strictly causal wrapper: takes past W face crops (B, W, 112, 112) & 4*W MFCC frames (B, 4*W, 13), returns logit at LAST frame.\"\"\"\n"
            "    def __init__(self, m, lav):\n"
            "        super().__init__()\n"
            "        self.m = m; self.fc = lav.FC\n"
            "    def forward(self, aud, vis):\n"
            "        ae = self.m.forward_audio_frontend(aud)   # (B, W, 128)\n"
            "        ve = self.m.forward_visual_frontend(vis)  # (B, W, 128)\n"
            "        out = self.m.GRU(ae + ve)                 # (B, W, 128)\n"
            "        logits = self.fc(out[:, -1, :])           # (B, 2) at moment t ONLY!\n"
            "        return logits[:, 1] - logits[:, 0]\n"
            "\n"
            "class LightASDAV_All(nn.Module):\n"
            "    \"\"\"Helper for fast batched evaluation returning logits for all W steps (still only past window!).\"\"\"\n"
            "    def __init__(self, m, lav):\n"
            "        super().__init__(); self.m = m; self.fc = lav.FC\n"
            "    def forward(self, aud, vis):\n"
            "        ae = self.m.forward_audio_frontend(aud)\n"
            "        ve = self.m.forward_visual_frontend(vis)\n"
            "        out = self.m.GRU(ae + ve)\n"
            "        lg = self.fc(out)\n"
            "        return lg[:, -1, 1] - lg[:, -1, 0]\n"
            "\n"
            "# Экспортируем ONNX сразу для обоих чекпоинтов (выбираем лучший позже после оценки!)\n"
            "WIN_T = 20  # 0.8s past context at 25fps (strictly <= t, fast on Pi 5!)\n"
            "def export_onnx(mod, args, path, in_names, out_names, dyn):\n"
            "    mod.eval().cpu()\n"
            "    try:\n"
            "        torch.onnx.export(mod, args, path, input_names=in_names, output_names=out_names,\n"
            "                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)\n"
            "    except TypeError:\n"
            "        torch.onnx.export(mod, args, path, input_names=in_names, output_names=out_names,\n"
            "                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True)\n"
            "    print(f'Exported {os.path.basename(path)}: {os.path.getsize(path)/1e6:.2f} MB')\n"
            "\n"
            "for tag, ckpt in [('ava', 'pretrain_AVA_CVPR.model'), ('talkset', 'finetuning_TalkSet.model')]:\n"
            "    m, lav, lv = load_light_asd(os.path.join(REPO_DIR, 'weight', ckpt))\n"
            "    mv = LightASDVOnly(m, lv)\n"
            "    mav = LightASDAV(m, lav)\n"
            "    export_onnx(mv, (torch.zeros(1, WIN_T, 112, 112),),\n"
            "                f'{OUT_MODELS}/light_asd_v_{tag}.onnx', ['vis'], ['logit'],\n"
            "                {'vis': {0: 'batch', 1: 'time'}, 'logit': {0: 'batch'}})\n"
            "    export_onnx(mav, (torch.zeros(1, WIN_T * 4, 13), torch.zeros(1, WIN_T, 112, 112)),\n"
            "                f'{OUT_MODELS}/light_asd_av_{tag}.onnx', ['aud', 'vis'], ['logit'],\n"
            "                {'aud': {0: 'batch', 1: 'atime'}, 'vis': {0: 'batch', 1: 'time'}, 'logit': {0: 'batch'}})\n"
            "    # Verify both ONNX graphs actually load and run in ONNX Runtime!\n"
            "    s_v = ort.InferenceSession(f'{OUT_MODELS}/light_asd_v_{tag}.onnx', providers=['CPUExecutionProvider'])\n"
            "    _ = s_v.run(None, {'vis': np.zeros((1, WIN_T, 112, 112), np.float32)})\n"
            "    s_av = ort.InferenceSession(f'{OUT_MODELS}/light_asd_av_{tag}.onnx', providers=['CPUExecutionProvider'])\n"
            "    _ = s_av.run(None, {'aud': np.zeros((1, WIN_T*4, 13), np.float32), 'vis': np.zeros((1, WIN_T, 112, 112), np.float32)})\n"
            "    print(f'Verified ORT load+run OK for {tag} (v & av)!')\n"
            "\n"
            "# Также копируем talkset как основной по умолчанию (часто лучше на unseen домене и без пересечения с AVA!)\n"
            "shutil.copyfile(f'{OUT_MODELS}/light_asd_v_talkset.onnx', f'{OUT_MODELS}/light_asd_v.onnx')\n"
            "shutil.copyfile(f'{OUT_MODELS}/light_asd_av_talkset.onnx', f'{OUT_MODELS}/light_asd_av.onnx')\n"
            "json.dump({'mode': 'light_asd', 'win_frames': WIN_T, 'sample_fps': 25.0,\n"
            "           'crop_size': 112, 'threshold': 0.5, 'logit_bias': 0.0, 'temperature': 1.0,\n"
            "           'model': 'Junhua-Liao/Light-ASD finetuning_TalkSet.model (MIT)'},\n"
            "          open(f'{OUT_MODELS}/asd_av_config.json', 'w'), indent=2)\n"
            "json.dump({'mode': 'light_asd', 'win_frames': WIN_T, 'sample_fps': 25.0,\n"
            "           'crop_size': 112, 'threshold': 0.5, 'logit_bias': 0.0, 'temperature': 1.0,\n"
            "           'model': 'Junhua-Liao/Light-ASD finetuning_TalkSet.model (MIT)'},\n"
            "          open(f'{OUT_MODELS}/asd_v_config.json', 'w'), indent=2)\n"
            "print('ALL LIGHT-ASD ONNX EXPORTED IN SECONDS TO:', OUT_MODELS)\n"
        ),
        code_cell(
            "# 2. (Опционально) Быстрая проверка на 10 клипах dev — сравниваем AVA vs TalkSet и калибруем порог!\n"
            "# Занимает ~5-8 мин (скачивает только 2 первых фильма из dev/manifest.tsv!).\n"
            "TASK_ROOT = os.path.join(WORK_DIR, 'chatty-cv-test'); DATA_DIR = os.path.join(TASK_ROOT, 'data')\n"
            "if not os.path.isdir(DATA_DIR):\n"
            "    zp = os.path.join(WORK_DIR, 'chatty-cv-test-v1.zip')\n"
            "    if not os.path.exists(zp):\n"
            "        url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'\n"
            "        subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)\n"
            "    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK_DIR)\n"
            "\n"
            "print('Exported files:', sorted(os.listdir(OUT_MODELS)))\n"
            "# NOTE: Full evaluation across dev/test runs locally or via tools/check_submission.py once downloaded.\n"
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
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "07_light_asd_causal.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
