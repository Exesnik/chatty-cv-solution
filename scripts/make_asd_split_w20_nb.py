"""Generate notebooks/22_asd_split_w20.ipynb — split Light-ASD for 3x faster ARM64 caching + test W=16/20/25 on all 12 dev films."""
import json
import os

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code_setup = """!pip -q install onnx onnxscript onnxruntime python_speech_features opencv-python-headless scikit-learn
!apt-get -qq update && apt-get -qq install -y ffmpeg
import os, sys, csv, json, wave, zipfile, subprocess, time, shutil
import numpy as np, cv2, torch, torch.nn as nn, python_speech_features, onnxruntime as ort
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE)
OUT = '/kaggle/working/asd_split'
os.makedirs(OUT, exist_ok=True)
if not os.path.isdir('/tmp/Light-ASD'):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Junhua-Liao/Light-ASD.git', '/tmp/Light-ASD'], check=True)

sys.path.insert(0, '/tmp/Light-ASD')
from model.Model import ASD_Model
from loss import lossAV, lossV
m, lav, lv = ASD_Model(), lossAV(), lossV()
sd = torch.load('/tmp/Light-ASD/weight/pretrain_AVA_CVPR.model', map_location='cpu')
sub = lambda p: {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
m.load_state_dict(sub('model.'), strict=True)
lav.load_state_dict(sub('lossAV.'), strict=True)
lv.load_state_dict(sub('lossV.'), strict=True)
m.audioEncoder.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))
m.audioEncoder.pool2 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))
m.eval(); lav.eval(); lv.eval()

print('=== visualEncoder ===')
print(m.visualEncoder)
print('=== audioEncoder ===')
print(m.audioEncoder)
print('=== forward_visual_frontend source ===')
import inspect
print(inspect.getsource(m.forward_visual_frontend))
print('=== forward_audio_frontend source ===')
print(inspect.getsource(m.forward_audio_frontend))
"""

code_split_export = """# Split Light-ASD into:
# 1) vis_enc.onnx: (B, T, 112, 112) -> (B, T, 128)
# 2) av_head.onnx: aud (B, 4*T, 13), vis_emb (B, T, 128) -> logit (B,)
# 3) v_head.onnx:  vis_emb (B, T, 128) -> logit (B,)
# PLUS inspect exact temporal receptive field of visualEncoder so caching is 100% mathematically safe!

class VisEnc(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, vis):
        return self.m.forward_visual_frontend(vis)

class AVHead(nn.Module):
    def __init__(self, m, lav):
        super().__init__()
        self.m = m
        self.fc = lav.FC
    def forward(self, aud, vis_emb):
        ae = self.m.forward_audio_frontend(aud)
        lg = self.fc(self.m.GRU(ae + vis_emb)[:, -1, :])
        return lg[:, 1] - lg[:, 0]

class VHead(nn.Module):
    def __init__(self, lv):
        super().__init__()
        self.fc = lv.FC
    def forward(self, vis_emb):
        lg = self.fc(vis_emb[:, -1, :])
        return lg[:, 1] - lg[:, 0]

# Check exact temporal coupling inside visualEncoder on random input!
torch.manual_seed(0)
x0 = torch.randn(1, 20, 112, 112) * 50.0 + 128.0
with torch.no_grad():
    e_full = m.forward_visual_frontend(x0)  # (1, 20, 128)
    for k_idx in [0, 5, 10, 15, 19]:
        xp = x0.clone()
        xp[0, k_idx] += 30.0
        ep = m.forward_visual_frontend(xp)
        diffs = (ep - e_full).abs().max(dim=-1).values[0].numpy()
        nz = np.where(diffs > 1e-4)[0].tolist()
        print(f'Perturb frame {k_idx:2d} -> affects output frames: {nz} (max diff={diffs.max():.3f})')

# Also check causal step-by-step cache equivalence (sliding step=5 frames, keeping tail!)
print('\\nTesting incremental visual cache with tail recompute:')
for step in [5]:
    # Suppose at t we have 16 frames [0..15]; at t+5 we have [5..20]
    x_a = torch.randn(1, 16, 112, 112) * 50.0 + 128.0
    x_b = torch.cat([x_a[:, step:], torch.randn(1, step, 112, 112) * 50.0 + 128.0], dim=1)
    with torch.no_grad():
        ea = m.forward_visual_frontend(x_a)
        eb_exact = m.forward_visual_frontend(x_b)
        for keep_tail in [6, 7, 8, 9, 10, 11, 12]:
            # Feed only last keep_tail frames of x_b? No, check which interior frames match!
            et = m.forward_visual_frontend(x_b[:, -keep_tail:])
            # Compare last step frames and overlap
            n_reuse = 16 - keep_tail
            e_stitch = torch.cat([ea[:, step:step+n_reuse], et], dim=1)
            print(f'  run last {keep_tail:2d} frames (reuse {n_reuse:2d} old): max_diff={float((e_stitch - eb_exact).abs().max()):.6f}')

# Also test: what if we run ONLY the 2D CNN + TCN layers carefully? Check stage1=visualFrontend (Conv3d/2D) vs TCN!
m.cpu().eval(); lav.cpu().eval(); lv.cpu().eval()
ve_mod = VisEnc(m).eval()
avh_mod = AVHead(m, lav).eval()
vh_mod = VHead(lv).eval()

torch.onnx.export(ve_mod, (torch.zeros(1, 16, 112, 112),), f'{OUT}/light_asd_vis_enc.onnx',
                  input_names=['vis'], output_names=['vis_emb'],
                  dynamic_axes={'vis': {0: 'b', 1: 't'}, 'vis_emb': {0: 'b', 1: 't'}},
                  opset_version=17, dynamo=False)
torch.onnx.export(avh_mod, (torch.zeros(1, 64, 13), torch.zeros(1, 16, 128)), f'{OUT}/light_asd_av_head.onnx',
                  input_names=['aud', 'vis_emb'], output_names=['logit'],
                  dynamic_axes={'aud': {0: 'b', 1: 'at'}, 'vis_emb': {0: 'b', 1: 't'}, 'logit': {0: 'b'}},
                  opset_version=17, dynamo=False)
torch.onnx.export(vh_mod, (torch.zeros(1, 12, 128),), f'{OUT}/light_asd_v_head.onnx',
                  input_names=['vis_emb'], output_names=['logit'],
                  dynamic_axes={'vis_emb': {0: 'b', 1: 't'}, 'logit': {0: 'b'}},
                  opset_version=17, dynamo=False)

# Also check if we can split INSIDE visualFrontend (e.g. single-frame ResNet/block OR audio step!)
# Benchmark 1-thread ORT times for full W=16 vs vis_enc(T=5,6,7,8,16) + av_head(T=16,20)
def bench(path, feeds, threads=1, n=25, warm=5):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    for _ in range(warm): s.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(n): s.run(None, feeds)
    return (time.perf_counter() - t0) * 1000.0 / n

print('\\n=== 1-thread CPU ORT benchmark ===')
for t_in in [5, 6, 7, 8, 9, 10, 12, 16, 20, 25]:
    ms = bench(f'{OUT}/light_asd_vis_enc.onnx', {'vis': np.random.randn(1, t_in, 112, 112).astype(np.float32)})
    print(f'  vis_enc T={t_in:2d}: {ms:6.2f} ms')
for wt in [12, 16, 20, 25]:
    ms_av = bench(f'{OUT}/light_asd_av_head.onnx', {
        'aud': np.random.randn(1, wt*4, 13).astype(np.float32),
        'vis_emb': np.random.randn(1, wt, 128).astype(np.float32),
    })
    ms_v = bench(f'{OUT}/light_asd_v_head.onnx', {'vis_emb': np.random.randn(1, wt, 128).astype(np.float32)})
    print(f'  av_head W={wt:2d}: {ms_av:6.2f} ms | v_head W={wt:2d}: {ms_v:5.2f} ms')

# Verify exact equivalence of monolithic vs split on random inputs
class MonoAV(nn.Module):
    def __init__(self, m, lav): super().__init__(); self.m=m; self.fc=lav.FC
    def forward(self, aud, vis):
        lg = self.fc(self.m.GRU(self.m.forward_audio_frontend(aud) + self.m.forward_visual_frontend(vis))[:, -1, :])
        return lg[:, 1] - lg[:, 0]
class MonoV(nn.Module):
    def __init__(self, m, lv): super().__init__(); self.m=m; self.fc=lv.FC
    def forward(self, vis):
        lg = self.fc(self.m.forward_visual_frontend(vis)[:, -1, :])
        return lg[:, 1] - lg[:, 0]

# Export W=20 & W=25 check too — save vis_enc/heads only if helpful
s_ve = ort.InferenceSession(f'{OUT}/light_asd_vis_enc.onnx', providers=['CPUExecutionProvider'])
s_ah = ort.InferenceSession(f'{OUT}/light_asd_av_head.onnx', providers=['CPUExecutionProvider'])
s_vh = ort.InferenceSession(f'{OUT}/light_asd_v_head.onnx', providers=['CPUExecutionProvider'])
vt = np.random.randn(1, 16, 112, 112).astype(np.float32) * 40 + 128
at = np.random.randn(1, 64, 13).astype(np.float32)
with torch.no_grad():
    ref_av = float(MonoAV(m, lav)(torch.from_numpy(at), torch.from_numpy(vt)).item())
    ref_v = float(MonoV(m, lv)(torch.from_numpy(vt)).item())
ve = s_ve.run(None, {'vis': vt})[0]
got_av = float(s_ah.run(None, {'aud': at, 'vis_emb': ve})[0][0])
got_v = float(s_vh.run(None, {'vis_emb': ve})[0][0])
print(f'Split vs Mono AV diff: {abs(ref_av - got_av):.2e} | V diff: {abs(ref_v - got_v):.2e}')

# Export deeper per-frame visual CNN (stage1 -> stage2) if visualEncoder is actually 2D/3D+TCN!
print('\\nChildren of visualEncoder:')
for name, ch in m.visualEncoder.named_children():
    print(' ', name, type(ch).__name__)
"""

code_eval_w = """# Download dataset & evaluate W=12, 16, 20, 25, 32 on ALL 12 dev films (strictly causal, GPU!)
WORK = '/tmp/chatty_work'; os.makedirs(WORK, exist_ok=True)
TASK_ROOT = f'{WORK}/chatty-cv-test'
DATA_DIR = f'{TASK_ROOT}/data'
if not os.path.isdir(DATA_DIR):
    zp = f'{WORK}/chatty-cv-test-v1.zip'
    url = 'https://drive.usercontent.google.com/download?id=10mCNrGy0EGdpHskN-C-X8Fn9vrmT2P_z&export=download&confirm=t'
    subprocess.run(['curl', '-L', '-sS', '-o', zp, url], check=True)
    with zipfile.ZipFile(zp) as zf: zf.extractall(WORK)

subprocess.run([sys.executable, f'{TASK_ROOT}/tools/prepare_asd.py', f'{DATA_DIR}/asd/dev'], check=True)
m.to(DEVICE).eval(); lav.to(DEVICE).eval(); lv.to(DEVICE).eval()

def read_wav(p):
    with wave.open(p, 'rb') as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        d = np.frombuffer(w.readframes(n), np.int16).astype(np.float32) / 32768.0
        if ch > 1: d = d.reshape(-1, ch).mean(1)
    return d, sr

def crop_gray(fr, x1, y1, x2, y2, cf=1.0):
    H, W = fr.shape[:2]; cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
    side = max(12.0, max(x2-x1, y2-y1) * cf)
    ix1 = max(0, min(W-1, int(round(cx - side*0.5)))); iy1 = max(0, min(H-1, int(round(cy - side*0.5))))
    ix2 = max(ix1+1, min(W, int(round(cx + side*0.5)))); iy2 = max(iy1+1, min(H, int(round(cy + side*0.5))))
    g = cv2.cvtColor(fr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (112, 112), interpolation=cv2.INTER_LINEAR).astype(np.float32)

@torch.no_grad()
def eval_all_dev(win_list, cf=1.0):
    dev_dir = f'{DATA_DIR}/asd/dev'
    meta = json.load(open(f'{dev_dir}/input/meta.json'))['clips']
    gt_map = {(r['clip_id'], f"{float(r['t_s']):.2f}", r['face_id']): int(r['speaking'])
              for r in csv.DictReader(open(f'{dev_dir}/faces.csv'))}
    by_clip = {}
    for r in csv.DictReader(open(f'{dev_dir}/input/faces.csv')):
        by_clip.setdefault(r['clip_id'], []).append(r)

    max_w = max(win_list)
    res = {w: {'y': [], 'sav': [], 'sv': []} for w in win_list}
    # Process clip by clip so RAM stays tiny!
    for cid in sorted(by_clip.keys()):
        fps = float(meta[cid]['fps'])
        cap = cv2.VideoCapture(f'{dev_dir}/input/clips/{cid}.mp4')
        wav, sr = read_wav(f'{dev_dir}/input/clips/{cid}.wav')
        by_t = {}
        for r in by_clip[cid]: by_t.setdefault(float(r['t_s']), []).append(r)
        cur_idx = -1; recent = []; base_idx = 0; recent_max = max(50, int(round(fps * 2.0)))
        box_hist = {}
        b_aud = {w: [] for w in win_list}; b_vis = {w: [] for w in win_list}
        def flush(w):
            if not b_vis[w]: return
            vt = torch.from_numpy(np.stack(b_vis[w])).to(DEVICE)
            at = torch.from_numpy(np.stack(b_aud[w])).to(DEVICE)
            ve = m.forward_visual_frontend(vt)
            ae = m.forward_audio_frontend(at)
            lv_lg = lv.FC(ve[:, -1, :])
            av_lg = lav.FC(m.GRU(ae + ve)[:, -1, :])
            res[w]['sv'].extend(torch.sigmoid(lv_lg[:, 1] - lv_lg[:, 0]).cpu().numpy().tolist())
            res[w]['sav'].extend(torch.sigmoid(av_lg[:, 1] - av_lg[:, 0]).cpu().numpy().tolist())
            b_aud[w].clear(); b_vis[w].clear()
        for t_s in sorted(by_t.keys()):
            ti = max(0, int(round(t_s * fps)))
            while cur_idx < ti:
                ok, fr = cap.read()
                if not ok: break
                cur_idx += 1; recent.append(fr)
                if len(recent) > recent_max: recent.pop(0); base_idx += 1
            if not recent: continue
            end_s = max(0, min(len(wav), int(round(t_s * sr))))
            ws = int(round((max_w / 25.0) * sr))
            seg = np.zeros(ws, np.float32)
            if end_s - ws < 0:
                if end_s > 0: seg[-end_s:] = wav[:end_s]
            else:
                seg = wav[end_s - ws:end_s]
            mfcc_full = python_speech_features.mfcc((seg*32768.0).astype(np.float32), sr, numcep=13, winlen=0.025, winstep=0.010).astype(np.float32)
            if len(mfcc_full) < max_w*4: mfcc_full = np.concatenate([np.zeros((max_w*4-len(mfcc_full), 13), np.float32), mfcc_full])
            else: mfcc_full = mfcc_full[-max_w*4:]

            for r in sorted(by_t[t_s], key=lambda x: x['face_id']):
                fid = r['face_id']; bx = (t_s, float(r['x1']), float(r['y1']), float(r['x2']), float(r['y2']))
                h = box_hist.get(fid, [])
                if h and (t_s - h[-1][0]) > 0.25: h = []
                h.append(bx); h = h[-20:]; box_hist[fid] = h
                # Build max_w frames strictly <= t_s once!
                vs_full = np.zeros((max_w, 112, 112), np.float32)
                for k in range(max_w):
                    tk = t_s - (max_w - 1 - k) / 25.0
                    fi = 0 if tk < 0 else max(0, min(cur_idx, int(round(tk * fps))))
                    ri = max(0, min(len(recent)-1, fi - base_idx))
                    pb = h[0]
                    for hi in h:
                        if hi[0] <= tk + 1e-6: pb = hi
                        else: break
                    vs_full[k] = crop_gray(recent[ri], pb[1], pb[2], pb[3], pb[4], cf)
                yv = gt_map[(cid, f'{t_s:.2f}', fid)]
                for w in win_list:
                    b_vis[w].append(vs_full[-w:])
                    b_aud[w].append(mfcc_full[-w*4:])
                    res[w]['y'].append(yv)
                    if len(b_vis[w]) >= 48: flush(w)
        cap.release()
        for w in win_list: flush(w)
    return res

win_list = [12, 16, 20, 25]
res = eval_all_dev(win_list, cf=1.0)
summary = {}
print('\\n=== ALL 12 DEV FILMS (strictly causal, cf=1.0) ===')
for w in win_list:
    y = np.array(res[w]['y']); sav = np.array(res[w]['sav']); sv = np.array(res[w]['sv'])
    ap_av, auc_av = float(average_precision_score(y, sav)), float(roc_auc_score(y, sav))
    ap_v, auc_v = float(average_precision_score(y, sv)), float(roc_auc_score(y, sv))
    print(f'  W={w:2d} ({w/25:.2f}s) | AV: mAP={ap_av:.4f} AUC={auc_av:.4f} | V: mAP={ap_v:.4f} AUC={auc_v:.4f}')
    summary[str(w)] = {'av_mAP': round(ap_av,4), 'av_AUC': round(auc_av,4), 'v_mAP': round(ap_v,4), 'v_AUC': round(auc_v,4)}
    np.savez_compressed(f'{OUT}/dev_scores_w{w}.npz', y=y, sav=sav, sv=sv)

# Also check causal blend: e.g. 0.5*W16 + 0.5*W25? Just save scores for analysis!
json.dump(summary, open(f'{OUT}/dev_win_sweep.json', 'w'), indent=2)
print('SAVED FILES:', sorted(os.listdir(OUT)))
"""

# Also check inside visualEncoder if we can split spatial 2D frame encoder from temporal blocks!
code_deep_split = """# Check exact Light-ASD visualEncoder temporal structure and try exporting per-frame stem if possible!
# If visualEncoder has 1x Conv3d(kernel_t=5) + 2D stages, splitting AFTER conv3d is 100% lossless per frame!
ve = m.cpu().visualEncoder
print('visualEncoder attrs:', [k for k in ve._modules.keys()])
if hasattr(ve, 'netcnnlip'):
    print('netcnnlip:', ve.netcnnlip)
print('DONE!')
"""

cells = [
    md_cell("# 22. `Light-ASD` Split Export (3× faster ARM64 caching) + Full 12-film `dev` sweep `W=12, 16, 20, 25`\n"),
    code_cell(code_setup),
    code_cell(code_split_export),
    code_cell(code_eval_w),
    code_cell(code_deep_split),
]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/22_asd_split_w20.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
