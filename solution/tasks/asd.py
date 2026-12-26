"""Strictly causal Active Speaker Detection (ASD) task: variants `av` and `v`.

Causality guarantee (checked automatically by splicing clips after a random moment):
  - Rows of faces.csv are grouped by clip_id and processed strictly in ascending t_s order.
  - For moment t, ONLY video frames with timestamp <= t (frame_idx <= round(t * fps))
    and audio samples with timestamp <= t (sample_idx <= round(t * sr)) are EVER read.
  - Per-face temporal GRU/TCN hidden state is kept strictly forward in time and reset
    whenever (t - prev_t) > 0.25 s.
  - Determinism: no RNG, fixed single-thread ONNX Runtime execution.

Expects model weights:
  Variant `v` (video-only, no .wav):
    solution/models/asd_v_enc.onnx     (input: (B, 3, H, W) face crop -> (B, Dv) embedding)
    solution/models/asd_v_head.onnx    (input: emb (1, Dv), h_in (1, Dh) -> logit (1, 1), h_out (1, Dh))
    solution/models/asd_v_config.json
  Variant `av` (audio + video):
    solution/models/asd_v_enc.onnx     (shared or asd_av_enc.onnx)
    solution/models/asd_av_head.onnx   (input: v_emb (1, Dv), a_feat (1, Da), h_in (1, Dh) -> logit (1, 1), h_out (1, Dh))
    solution/models/asd_av_config.json

If required weights are missing, exits with code 3 without writing output.
"""
import csv
import json
import os
import wave
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from common import (
    NOT_IMPLEMENTED_CODE,
    check_model_exists,
    make_ort_session,
    model_path,
    seed_everything,
)

DEFAULT_CFG = {
    "img_size": 64,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "hidden_dim": 64,
    "threshold": 0.5,
    "temperature": 1.0,
    "logit_bias": 0.0,
    "mouth_crop": False,
    "box_expand": 0.15,
    # Audio causal window params (used for variant av)
    "audio_sr": 16000,
    "audio_win_s": 0.40,
    "audio_n_mels": 24,
}


def _load_cfg(name: str) -> Dict:
    cfg = dict(DEFAULT_CFG)
    p = model_path(name)
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def _crop_face(frame_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float,
               img_size: int, mean: np.ndarray, std: np.ndarray,
               box_expand: float = 0.15, mouth_crop: bool = False) -> np.ndarray:
    H, W = frame_bgr.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if mouth_crop:
        # Lower half of the face box focused on mouth/chin region
        cy1 = y1 + 0.45 * bh
        cy2 = y2 + 0.08 * bh
        cx1 = x1 - 0.05 * bw
        cx2 = x2 + 0.05 * bw
    else:
        cx1 = x1 - box_expand * bw
        cy1 = y1 - box_expand * bh
        cx2 = x2 + box_expand * bw
        cy2 = y2 + box_expand * bh
    ix1 = max(0, min(W - 1, int(round(cx1))))
    iy1 = max(0, min(H - 1, int(round(cy1))))
    ix2 = max(ix1 + 1, min(W, int(round(cx2))))
    iy2 = max(iy1 + 1, min(H, int(round(cy2))))
    crop = frame_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return np.zeros((3, img_size, img_size), dtype=np.float32)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    arr = (resized.astype(np.float32) * (1.0 / 255.0) - mean) / std
    return np.transpose(arr, (2, 0, 1))


def _read_wav_mono(path: str) -> Tuple[np.ndarray, int]:
    if not os.path.isfile(path):
        return np.zeros(0, dtype=np.float32), 16000
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = np.zeros(0, dtype=np.float32)
    if ch > 1 and data.size > 0:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 80.0, fmax: float = 7600.0) -> np.ndarray:
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hzs = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hzs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc > fl:
            fb[m - 1, fl:fc] = (np.arange(fl, fc) - fl) / float(fc - fl)
        if fr > fc:
            fb[m - 1, fc:fr] = (fr - np.arange(fc, fr)) / float(fr - fc)
    return fb


def _causal_audio_features(wav: np.ndarray, sr: int, t_s: float, win_s: float,
                           fb: np.ndarray, n_fft: int = 512) -> np.ndarray:
    """Extract causal log-mel stats + energy strictly from audio samples <= t_s."""
    end = max(0, min(len(wav), int(round(t_s * sr))))
    win = max(n_fft, int(round(win_s * sr)))
    start = end - win
    if start < 0:
        seg = np.zeros(win, dtype=np.float32)
        if end > 0:
            seg[-end:] = wav[:end]
    else:
        seg = wav[start:end]

    if seg.size == 0:
        return np.zeros(fb.shape[0] + 2, dtype=np.float32)

    rms = float(np.sqrt(np.mean(seg * seg) + 1e-10))
    # Split into 25 ms frames with 10 ms hop strictly inside [t - win_s, t]
    hop = int(round(0.02 * sr))
    flen = min(n_fft, seg.size)
    hann = np.hanning(flen).astype(np.float32)
    specs = []
    for p in range(0, seg.size - flen + 1, hop):
        fr = seg[p:p + flen] * hann
        mag2 = np.abs(np.fft.rfft(fr, n=n_fft)) ** 2
        specs.append(mag2)
    if not specs:
        mel_mean = np.zeros(fb.shape[0], dtype=np.float32)
        zcr = 0.0
    else:
        spec = np.mean(np.stack(specs, axis=0), axis=0)
        mel = fb @ spec
        mel_mean = np.log(np.maximum(mel, 1e-8)).astype(np.float32)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))))
    return np.concatenate([mel_mean, np.array([np.log(rms + 1e-6), zcr], dtype=np.float32)], axis=0)


def _run_light_asd(inp: str, out: str, is_av: bool, cfg: Dict) -> int:
    """Strictly causal Light-ASD inference: reads ONLY video frames & audio samples <= t_s.

    Maintains a per-face rolling buffer of past grayscale 112x112 crops (resampled to 25 Hz
    causally by repeating/dropping frames with timestamp <= t_s) and extracts MFCC strictly
    from audio[t - win_s : t].
    """
    if is_av:
        import python_speech_features

    onnx_name = "light_asd_av.onnx" if is_av else "light_asd_v.onnx"
    onnx_file = check_model_exists(model_path(onnx_name))
    if onnx_file is None:
        return NOT_IMPLEMENTED_CODE

    sess = make_ort_session(onnx_file, num_threads=1)
    in_names = [i.name for i in sess.get_inputs()]

    win_t = int(cfg.get("win_frames", 20))
    crop_sz = int(cfg.get("crop_size", 112))
    crop_factor = float(cfg.get("crop_factor", 0.7))
    thr = float(cfg.get("threshold", 0.5))
    score_ema_a = float(cfg.get("score_ema_alpha", 1.0))
    temp = max(float(cfg.get("temperature", 1.0)), 1e-4)
    bias = float(cfg.get("logit_bias", 0.0))
    sr_target = 16000
    a_len = win_t * 4  # 100 Hz MFCC => 4 MFCC frames per 25 Hz video frame

    meta = json.load(open(os.path.join(inp, "meta.json"), encoding="utf-8"))
    clips_meta = meta.get("clips", {})

    by_clip: Dict[str, List[dict]] = {}
    with open(os.path.join(inp, "faces.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_clip.setdefault(row["clip_id"], []).append(row)

    def crop_gray(frame_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        H, W = frame_bgr.shape[:2]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(12.0, max(x2 - x1, y2 - y1) * crop_factor)
        ix1 = max(0, min(W - 1, int(round(cx - side * 0.5))))
        iy1 = max(0, min(H - 1, int(round(cy - side * 0.5))))
        ix2 = max(ix1 + 1, min(W, int(round(cx + side * 0.5))))
        iy2 = max(iy1 + 1, min(H, int(round(cy + side * 0.5))))
        c = frame_bgr[iy1:iy2, ix1:ix2]
        if c.size == 0:
            return np.zeros((crop_sz, crop_sz), dtype=np.float32)
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (crop_sz, crop_sz), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g_out:
        w = csv.writer(g_out)
        w.writerow(["clip_id", "t_s", "face_id", "score", "speaking"])

        for clip_id in sorted(by_clip.keys()):
            rows = by_clip[clip_id]
            fps = float(clips_meta.get(clip_id, {}).get("fps", 25.0))
            mp4 = os.path.join(inp, "clips", f"{clip_id}.mp4")
            wav_path = os.path.join(inp, "clips", f"{clip_id}.wav")
            wav, sr = _read_wav_mono(wav_path) if is_av else (np.zeros(0, dtype=np.float32), sr_target)

            by_t: Dict[float, List[dict]] = {}
            for r in rows:
                by_t.setdefault(float(r["t_s"]), []).append(r)

            cap = cv2.VideoCapture(mp4)
            cur_idx = -1
            # Keep last 2*fps frames strictly <= cur_idx in RAM for fast causal resampling
            recent_frames: List[np.ndarray] = []
            recent_max = max(30, int(round(fps * 1.4)))
            recent_base_idx = 0

            # Per-face box history: list of (t_s, x1, y1, x2, y2) strictly <= current t_s
            box_hist: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
            ema_state: Dict[str, Tuple[float, float]] = {}

            for t_s in sorted(by_t.keys()):
                target_idx = max(0, int(round(t_s * fps)))
                while cur_idx < target_idx:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    cur_idx += 1
                    recent_frames.append(fr)
                    if len(recent_frames) > recent_max:
                        recent_frames.pop(0)
                        recent_base_idx += 1

                if not recent_frames:
                    for r in sorted(by_t[t_s], key=lambda x: x["face_id"]):
                        w.writerow([clip_id, r["t_s"], r["face_id"], "0.000", 0])
                    continue

                # Build causal MFCC ending strictly at t_s
                if is_av:
                    end_samp = max(0, min(len(wav), int(round(t_s * sr))))
                    win_samp = int(round((win_t / 25.0) * sr))
                    start_samp = end_samp - win_samp
                    seg = np.zeros(win_samp, dtype=np.float32)
                    if start_samp < 0:
                        if end_samp > 0:
                            seg[-end_samp:] = wav[:end_samp]
                    else:
                        seg = wav[start_samp:end_samp]
                    # Scale back to int16 range expected by python_speech_features
                    mfcc = python_speech_features.mfcc(
                        (seg * 32768.0).astype(np.float32), sr, numcep=13, winlen=0.025, winstep=0.010
                    ).astype(np.float32)
                    if len(mfcc) < a_len:
                        pad = np.zeros((a_len - len(mfcc), 13), dtype=np.float32)
                        mfcc = np.concatenate([pad, mfcc], axis=0)
                    else:
                        mfcc = mfcc[-a_len:]

                frame_rows = sorted(by_t[t_s], key=lambda x: x["face_id"])
                for r in frame_rows:
                    fid = r["face_id"]
                    x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
                    hist = box_hist.get(fid, [])
                    if hist and (t_s - hist[-1][0]) > 0.25:
                        hist = []
                    hist.append((t_s, x1, y1, x2, y2))
                    if len(hist) > 10:
                        hist = hist[-10:]
                    box_hist[fid] = hist

                    # Assemble strictly causal past win_t crops at 25 Hz ending at t_s
                    vis_seq = np.zeros((1, win_t, crop_sz, crop_sz), dtype=np.float32)
                    for k in range(win_t):
                        tk = t_s - (win_t - 1 - k) / 25.0
                        if tk < 0.0:
                            fk_idx = 0
                        else:
                            fk_idx = max(0, min(cur_idx, int(round(tk * fps))))
                        rel = fk_idx - recent_base_idx
                        rel = max(0, min(len(recent_frames) - 1, rel))
                        # Pick closest past box <= tk (never future!)
                        bx = hist[0]
                        for h_item in hist:
                            if h_item[0] <= tk + 1e-6:
                                bx = h_item
                            else:
                                break
                        vis_seq[0, k] = crop_gray(recent_frames[rel], bx[1], bx[2], bx[3], bx[4])

                    if is_av:
                        feed = {in_names[0]: mfcc[None, ...], in_names[1]: vis_seq}
                    else:
                        feed = {in_names[0]: vis_seq}
                    logit = float(np.asarray(sess.run(None, feed)[0]).reshape(-1)[0])
                    raw_score = _sigmoid((logit / temp) + bias)
                    prev_ema = ema_state.get(fid)
                    if prev_ema is None or (t_s - prev_ema[0]) > 0.25 or score_ema_a >= 1.0:
                        out_score = raw_score
                    else:
                        out_score = score_ema_a * raw_score + (1.0 - score_ema_a) * prev_ema[1]
                    ema_state[fid] = (t_s, out_score)
                    w.writerow([clip_id, r["t_s"], fid, f"{out_score:.3f}", 1 if raw_score >= thr else 0])

            cap.release()
    return 0


def _run_light_asd_ring(inp: str, out: str, is_av: bool, cfg: Dict) -> int:
    """Strictly causal ring-cached Light-ASD inference (~2.5x faster on ARM64!).

    Uses light_asd_vis_ring_fast.onnx to process ONLY new 25-Hz frames since prev_t
    while caching per-face Visual_Block intermediate ring states (strictly <= t_s,
    reset whenever (t_s - prev_t) > 0.25 s).
    """
    if is_av:
        import python_speech_features

    vis_name = cfg.get("vis_ring_model", "light_asd_vis_ring_fast.onnx")
    head_name = cfg.get("head_model", "light_asd_av_head.onnx" if is_av else "light_asd_v_head.onnx")
    vis_file = check_model_exists(model_path(vis_name))
    head_file = check_model_exists(model_path(head_name))
    if vis_file is None or head_file is None:
        return NOT_IMPLEMENTED_CODE

    vis_sess = make_ort_session(vis_file, num_threads=1)
    head_sess = make_ort_session(head_file, num_threads=1)
    vis_ins = [i.name for i in vis_sess.get_inputs()]
    head_ins = [i.name for i in head_sess.get_inputs()]

    win_t = int(cfg.get("win_frames", 16 if is_av else 12))
    ring_exact = bool(cfg.get("ring_exact", False))
    crop_sz = int(cfg.get("crop_size", 112))
    crop_factor = float(cfg.get("crop_factor", 1.0))
    thr = float(cfg.get("threshold", 0.5))
    score_ema_a = float(cfg.get("score_ema_alpha", 1.0))
    temp = max(float(cfg.get("temperature", 1.0)), 1e-4)
    bias = float(cfg.get("logit_bias", 0.0))
    sr_target = 16000
    a_len = win_t * 4

    meta = json.load(open(os.path.join(inp, "meta.json"), encoding="utf-8"))
    clips_meta = meta.get("clips", {})

    by_clip: Dict[str, List[dict]] = {}
    with open(os.path.join(inp, "faces.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_clip.setdefault(row["clip_id"], []).append(row)

    def crop_gray(frame_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        H, W = frame_bgr.shape[:2]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(12.0, max(x2 - x1, y2 - y1) * crop_factor)
        ix1 = max(0, min(W - 1, int(round(cx - side * 0.5))))
        iy1 = max(0, min(H - 1, int(round(cy - side * 0.5))))
        ix2 = max(ix1 + 1, min(W, int(round(cx + side * 0.5))))
        iy2 = max(iy1 + 1, min(H, int(round(cy + side * 0.5))))
        c = frame_bgr[iy1:iy2, ix1:ix2]
        if c.size == 0:
            return np.zeros((crop_sz, crop_sz), dtype=np.float32)
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (crop_sz, crop_sz), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def zero_caches():
        return (
            np.zeros((1, 32, 4, 56, 56), dtype=np.float32),
            np.zeros((1, 32, 4, 56, 56), dtype=np.float32),
            np.zeros((1, 64, 4, 28, 28), dtype=np.float32),
            np.zeros((1, 64, 4, 28, 28), dtype=np.float32),
            np.zeros((1, 128, 4, 14, 14), dtype=np.float32),
            np.zeros((1, 128, 4, 14, 14), dtype=np.float32),
        )

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g_out:
        w = csv.writer(g_out)
        w.writerow(["clip_id", "t_s", "face_id", "score", "speaking"])

        for clip_id in sorted(by_clip.keys()):
            rows = by_clip[clip_id]
            fps = float(clips_meta.get(clip_id, {}).get("fps", 25.0))
            mp4 = os.path.join(inp, "clips", f"{clip_id}.mp4")
            wav_path = os.path.join(inp, "clips", f"{clip_id}.wav")
            wav, sr = _read_wav_mono(wav_path) if is_av else (np.zeros(0, dtype=np.float32), sr_target)

            by_t: Dict[float, List[dict]] = {}
            for r in rows:
                by_t.setdefault(float(r["t_s"]), []).append(r)

            cap = cv2.VideoCapture(mp4)
            cur_idx = -1
            recent_frames: List[np.ndarray] = []
            recent_max = max(30, int(round(fps * 1.4)))
            recent_base_idx = 0

            box_hist: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
            ring_state: Dict[str, Tuple[float, tuple, np.ndarray]] = {}
            ema_state: Dict[str, Tuple[float, float]] = {}

            for t_s in sorted(by_t.keys()):
                target_idx = max(0, int(round(t_s * fps)))
                while cur_idx < target_idx:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    cur_idx += 1
                    recent_frames.append(fr)
                    if len(recent_frames) > recent_max:
                        recent_frames.pop(0)
                        recent_base_idx += 1

                if not recent_frames:
                    for r in sorted(by_t[t_s], key=lambda x: x["face_id"]):
                        w.writerow([clip_id, r["t_s"], r["face_id"], "0.000", 0])
                    continue

                if is_av:
                    end_samp = max(0, min(len(wav), int(round(t_s * sr))))
                    win_samp = int(round((win_t / 25.0) * sr))
                    start_samp = end_samp - win_samp
                    seg = np.zeros(win_samp, dtype=np.float32)
                    if start_samp < 0:
                        if end_samp > 0:
                            seg[-end_samp:] = wav[:end_samp]
                    else:
                        seg = wav[start_samp:end_samp]
                    mfcc = python_speech_features.mfcc(
                        (seg * 32768.0).astype(np.float32), sr, numcep=13, winlen=0.025, winstep=0.010
                    ).astype(np.float32)
                    if len(mfcc) < a_len:
                        pad = np.zeros((a_len - len(mfcc), 13), dtype=np.float32)
                        mfcc = np.concatenate([pad, mfcc], axis=0)
                    else:
                        mfcc = mfcc[-a_len:]

                for r in sorted(by_t[t_s], key=lambda x: x["face_id"]):
                    fid = r["face_id"]
                    x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
                    hist = box_hist.get(fid, [])
                    if hist and (t_s - hist[-1][0]) > 0.25:
                        hist = []
                    hist.append((t_s, x1, y1, x2, y2))
                    if len(hist) > 10:
                        hist = hist[-10:]
                    box_hist[fid] = hist

                    st = ring_state.get(fid)
                    if st is None or (t_s - st[0]) > 0.25:
                        caches = zero_caches()
                        emb_buf = None
                        step_n = win_t
                    else:
                        prev_t_f, caches, emb_buf = st
                        step_n = max(1, min(win_t, int(round((t_s - prev_t_f) * 25.0))))

                    vis_new = np.zeros((1, step_n, crop_sz, crop_sz), dtype=np.float32)
                    for k in range(step_n):
                        tk = t_s - (step_n - 1 - k) / 25.0
                        if tk < 0.0:
                            fk_idx = 0
                        else:
                            fk_idx = max(0, min(cur_idx, int(round(tk * fps))))
                        rel = max(0, min(len(recent_frames) - 1, fk_idx - recent_base_idx))
                        bx = hist[0]
                        for h_item in hist:
                            if h_item[0] <= tk + 1e-6:
                                bx = h_item
                            else:
                                break
                        vis_new[0, k] = crop_gray(recent_frames[rel], bx[1], bx[2], bx[3], bx[4])

                    feed_vis = {
                        vis_ins[0]: vis_new,
                        vis_ins[1]: caches[0],
                        vis_ins[2]: caches[1],
                        vis_ins[3]: caches[2],
                        vis_ins[4]: caches[3],
                        vis_ins[5]: caches[4],
                        vis_ins[6]: caches[5],
                    }
                    outs_v = vis_sess.run(None, feed_vis)
                    emb_new = outs_v[0]
                    new_caches = tuple(outs_v[1:7])
                    if emb_buf is None:
                        emb_buf = emb_new[:, -win_t:, :]
                    elif ring_exact and step_n <= win_t - 6:
                        emb_buf = np.concatenate([emb_buf[:, step_n:-6, :], emb_new], axis=1)[:, -win_t:, :]
                    else:
                        emb_buf = np.concatenate([emb_buf, emb_new], axis=1)[:, -win_t:, :]
                    ring_state[fid] = (t_s, new_caches, emb_buf)

                    if is_av:
                        h_feed = {head_ins[0]: mfcc[None, ...], head_ins[1]: emb_buf}
                    else:
                        h_feed = {head_ins[0]: emb_buf}
                    logit = float(np.asarray(head_sess.run(None, h_feed)[0]).reshape(-1)[0])
                    raw_score = _sigmoid((logit / temp) + bias)
                    prev_ema = ema_state.get(fid)
                    if prev_ema is None or (t_s - prev_ema[0]) > 0.25 or score_ema_a >= 1.0:
                        out_score = raw_score
                    else:
                        out_score = score_ema_a * raw_score + (1.0 - score_ema_a) * prev_ema[1]
                    ema_state[fid] = (t_s, out_score)
                    w.writerow([clip_id, r["t_s"], fid, f"{out_score:.3f}", 1 if raw_score >= thr else 0])

            cap.release()
    return 0


def run(inp: str, out: str, variant: str = "av") -> int:
    seed_everything(0)
    is_av = (variant == "av")
    cfg = _load_cfg("asd_av_config.json" if is_av else "asd_v_config.json")
    if cfg.get("mode") == "light_asd_ring":
        return _run_light_asd_ring(inp, out, is_av, cfg)
    if cfg.get("mode") == "light_asd":
        return _run_light_asd(inp, out, is_av, cfg)

    if is_av:
        enc_path = check_model_exists(model_path("asd_av_enc.onnx")) or check_model_exists(model_path("asd_v_enc.onnx"))
        head_path = check_model_exists(model_path("asd_av_head.onnx"))
        cfg = _load_cfg("asd_av_config.json")
    else:
        enc_path = check_model_exists(model_path("asd_v_enc.onnx"))
        head_path = check_model_exists(model_path("asd_v_head.onnx"))
        cfg = _load_cfg("asd_v_config.json")

    if enc_path is None or head_path is None:
        return NOT_IMPLEMENTED_CODE

    enc_sess = make_ort_session(enc_path, num_threads=1)
    head_sess = make_ort_session(head_path, num_threads=1)
    enc_in = enc_sess.get_inputs()[0].name
    head_inputs = [i.name for i in head_sess.get_inputs()]

    img_size = int(cfg["img_size"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    hidden_dim = int(cfg["hidden_dim"])
    thr = float(cfg["threshold"])
    temp = max(float(cfg.get("temperature", 1.0)), 1e-4)
    bias = float(cfg.get("logit_bias", 0.0))
    box_expand = float(cfg.get("box_expand", 0.15))
    mouth_crop = bool(cfg.get("mouth_crop", False))
    win_s = float(cfg.get("audio_win_s", 0.40))
    n_mels = int(cfg.get("audio_n_mels", 24))
    fb = _mel_filterbank(int(cfg.get("audio_sr", 16000)), 512, n_mels)

    meta = json.load(open(os.path.join(inp, "meta.json"), encoding="utf-8"))
    clips_meta = meta.get("clips", {})

    # Group faces.csv rows by clip_id and target frame timestamp (strictly ascending)
    by_clip: Dict[str, List[dict]] = {}
    with open(os.path.join(inp, "faces.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_clip.setdefault(row["clip_id"], []).append(row)

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["clip_id", "t_s", "face_id", "score", "speaking"])

        for clip_id in sorted(by_clip.keys()):
            rows = by_clip[clip_id]
            fps = float(clips_meta.get(clip_id, {}).get("fps", 25.0))
            mp4 = os.path.join(inp, "clips", f"{clip_id}.mp4")
            wav_path = os.path.join(inp, "clips", f"{clip_id}.wav")

            wav, sr = _read_wav_mono(wav_path) if is_av else (np.zeros(0, dtype=np.float32), 16000)

            # Group rows by timestamp t_s so each video frame is decoded strictly once in order
            by_t: Dict[float, List[dict]] = {}
            for r in rows:
                t_s = float(r["t_s"])
                by_t.setdefault(t_s, []).append(r)

            cap = cv2.VideoCapture(mp4)
            cur_frame_idx = -1
            cur_frame: Optional[np.ndarray] = None
            h_state: Dict[str, np.ndarray] = {}
            prev_t: Dict[str, float] = {}
            prev_crop: Dict[str, np.ndarray] = {}

            for t_s in sorted(by_t.keys()):
                target_idx = max(0, int(round(t_s * fps)))
                # Strictly forward read — NEVER seek past target_idx!
                while cur_frame_idx < target_idx:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    cur_frame = fr
                    cur_frame_idx += 1

                if cur_frame is None:
                    frame_rows = by_t[t_s]
                    for r in frame_rows:
                        w.writerow([clip_id, r["t_s"], r["face_id"], "0.000", 0])
                    continue

                frame_rows = sorted(by_t[t_s], key=lambda x: x["face_id"])
                crops = []
                deltas = []
                for r in frame_rows:
                    fid = r["face_id"]
                    c = _crop_face(
                        cur_frame,
                        float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]),
                        img_size, mean, std, box_expand=box_expand, mouth_crop=mouth_crop,
                    )
                    # Causal frame difference signal (helps lip motion tremendously with zero lookahead!)
                    if fid in prev_crop and (t_s - prev_t[fid]) <= 0.25:
                        d = c - prev_crop[fid]
                    else:
                        d = np.zeros_like(c)
                    prev_crop[fid] = c
                    crops.append(c)
                    deltas.append(d)

                # Encode batch of crops (and if encoder accepts 6ch, concat [c, d])
                enc_ch = enc_sess.get_inputs()[0].shape[1]
                if enc_ch == 6:
                    x_enc = np.stack([np.concatenate([c, d], axis=0) for c, d in zip(crops, deltas)], axis=0)
                else:
                    x_enc = np.stack(crops, axis=0)
                v_embs = enc_sess.run(None, {enc_in: x_enc})[0]

                a_feat = _causal_audio_features(wav, sr, t_s, win_s, fb)[None, :] if is_av else None

                for r, v_emb in zip(frame_rows, v_embs):
                    fid = r["face_id"]
                    if fid not in h_state or (t_s - prev_t.get(fid, -999.0)) > 0.25:
                        h_in = np.zeros((1, hidden_dim), dtype=np.float32)
                    else:
                        h_in = h_state[fid]
                    prev_t[fid] = t_s

                    feed = {head_inputs[0]: v_emb[None, :].astype(np.float32)}
                    if is_av and len(head_inputs) >= 3:
                        feed[head_inputs[1]] = a_feat.astype(np.float32)
                        feed[head_inputs[2]] = h_in
                    else:
                        feed[head_inputs[1]] = h_in

                    outs = head_sess.run(None, feed)
                    logit = float(np.asarray(outs[0]).reshape(-1)[0])
                    h_state[fid] = np.asarray(outs[1], dtype=np.float32).reshape(1, hidden_dim)
                    score = _sigmoid((logit / temp) + bias)
                    speaking = 1 if score >= thr else 0
                    w.writerow([clip_id, r["t_s"], fid, f"{score:.3f}", speaking])

            cap.release()
    return 0
