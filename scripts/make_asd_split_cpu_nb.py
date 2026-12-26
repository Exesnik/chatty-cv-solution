"""Generate notebooks/22b_asd_split_cpu.ipynb — instant CPU Light-ASD split export, temporal coupling analysis, and 1-thread ORT benchmark."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip -q install onnx onnxscript onnxruntime opencv-python-headless
import os, sys, json, inspect, subprocess, time
import numpy as np, torch, torch.nn as nn, onnxruntime as ort

OUT = '/kaggle/working/asd_split_cpu'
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

print('=== forward_visual_frontend ===')
print(inspect.getsource(m.forward_visual_frontend))
print('=== forward_audio_frontend ===')
print(inspect.getsource(m.forward_audio_frontend))
print('=== visualEncoder children ===')
for nm, ch in m.visualEncoder.named_children():
    print(' ', nm, type(ch).__name__)
print('=== visualEncoder ===')
print(m.visualEncoder)

# Exact temporal receptive field test!
torch.manual_seed(0)
x0 = torch.randn(1, 20, 112, 112) * 50.0 + 128.0
with torch.no_grad():
    e_full = m.forward_visual_frontend(x0)
    print('\\n=== Perturbation test (temporal coupling of visualEncoder) ===')
    for k_idx in [0, 5, 10, 15, 19]:
        xp = x0.clone(); xp[0, k_idx] += 30.0
        ep = m.forward_visual_frontend(xp)
        diffs = (ep - e_full).abs().max(dim=-1).values[0].numpy()
        nz = np.where(diffs > 1e-4)[0].tolist()
        print(f'  frame {k_idx:2d} -> affects output frames {nz} (max={diffs.max():.3f})')

# Also test sliding window reuse with step=5 (0.2s)!
print('\\n=== Step=5 sliding cache equivalence (W=16) ===')
x_a = torch.randn(1, 16, 112, 112) * 50.0 + 128.0
x_b = torch.cat([x_a[:, 5:], torch.randn(1, 5, 112, 112) * 50.0 + 128.0], dim=1)
with torch.no_grad():
    ea = m.forward_visual_frontend(x_a)
    eb_exact = m.forward_visual_frontend(x_b)
    for keep_tail in [5, 6, 7, 8, 9, 10, 11, 12, 14]:
        et = m.forward_visual_frontend(x_b[:, -keep_tail:])
        n_reuse = 16 - keep_tail
        if n_reuse > 0:
            e_st = torch.cat([ea[:, 5:5+n_reuse], et], dim=1)
        else:
            e_st = et
        print(f'  tail={keep_tail:2d} (reuse {n_reuse:2d}): max_diff={float((e_st-eb_exact).abs().max()):.6f} | last_diff={float((e_st[:,-1]-eb_exact[:,-1]).abs().max()):.6f}')

# Also test audio frontend temporal coupling (step=20 MFCC frames for 0.2s)!
torch.manual_seed(0)
a0 = torch.randn(1, 64, 13)
with torch.no_grad():
    af = m.forward_audio_frontend(a0)
    ap = a0.clone(); ap[0, 60] += 5.0
    da = (m.forward_audio_frontend(ap) - af).abs().max(dim=-1).values[0].numpy()
    print('\\n=== Audio perturbation frame 60 -> affects:', np.where(da > 1e-4)[0].tolist())

# Export clean split ONNX modules
class VisEnc(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, vis): return self.m.forward_visual_frontend(vis)

class AVHead(nn.Module):
    def __init__(self, m, lav): super().__init__(); self.m = m; self.fc = lav.FC
    def forward(self, aud, vis_emb):
        ae = self.m.forward_audio_frontend(aud)
        lg = self.fc(self.m.GRU(ae + vis_emb)[:, -1, :])
        return lg[:, 1] - lg[:, 0]

class VHead(nn.Module):
    def __init__(self, lv): super().__init__(); self.fc = lv.FC
    def forward(self, vis_emb):
        lg = self.fc(vis_emb[:, -1, :])
        return lg[:, 1] - lg[:, 0]

def export_ox(mod, args, path, in_names, out_names, dyn):
    try:
        torch.onnx.export(mod, args, path, input_names=in_names, output_names=out_names,
                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(mod, args, path, input_names=in_names, output_names=out_names,
                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True)

export_ox(VisEnc(m).eval(), (torch.zeros(1, 16, 112, 112),), f'{OUT}/light_asd_vis_enc.onnx',
          ['vis'], ['vis_emb'], {'vis': {0: 'b', 1: 't'}, 'vis_emb': {0: 'b', 1: 't'}})
export_ox(AVHead(m, lav).eval(), (torch.zeros(1, 64, 13), torch.zeros(1, 16, 128)), f'{OUT}/light_asd_av_head.onnx',
          ['aud', 'vis_emb'], ['logit'], {'aud': {0: 'b', 1: 'at'}, 'vis_emb': {0: 'b', 1: 't'}, 'logit': {0: 'b'}})
export_ox(VHead(lv).eval(), (torch.zeros(1, 12, 128),), f'{OUT}/light_asd_v_head.onnx',
          ['vis_emb'], ['logit'], {'vis_emb': {0: 'b', 1: 't'}, 'logit': {0: 'b'}})

# Also benchmark pure 2D CNN vs temporal inside visualEncoder by exporting 1-step & audio-only!
class AudEnc(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, aud): return self.m.forward_audio_frontend(aud)
class AVFuse(nn.Module):
    def __init__(self, m, lav): super().__init__(); self.m = m; self.fc = lav.FC
    def forward(self, aud_emb, vis_emb):
        lg = self.fc(self.m.GRU(aud_emb + vis_emb)[:, -1, :])
        return lg[:, 1] - lg[:, 0]

export_ox(AudEnc(m).eval(), (torch.zeros(1, 64, 13),), f'{OUT}/light_asd_aud_enc.onnx',
          ['aud'], ['aud_emb'], {'aud': {0: 'b', 1: 'at'}, 'aud_emb': {0: 'b', 1: 't'}})
export_ox(AVFuse(m, lav).eval(), (torch.zeros(1, 16, 128), torch.zeros(1, 16, 128)), f'{OUT}/light_asd_av_fuse.onnx',
          ['aud_emb', 'vis_emb'], ['logit'], {'aud_emb': {0: 'b', 1: 't'}, 'vis_emb': {0: 'b', 1: 't'}, 'logit': {0: 'b'}})

def bench(path, feeds, n=25, warm=5):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    for _ in range(warm): s.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(n): s.run(None, feeds)
    return (time.perf_counter() - t0) * 1000.0 / n

print('\\n=== 1-thread CPU ORT benchmark ===')
for t_in in [5, 6, 7, 8, 9, 10, 12, 16, 20]:
    ms = bench(f'{OUT}/light_asd_vis_enc.onnx', {'vis': np.random.randn(1, t_in, 112, 112).astype(np.float32)})
    print(f'  vis_enc T={t_in:2d}: {ms:6.2f} ms')
for wt in [12, 16, 20]:
    ms_avh = bench(f'{OUT}/light_asd_av_head.onnx', {'aud': np.random.randn(1, wt*4, 13).astype(np.float32), 'vis_emb': np.random.randn(1, wt, 128).astype(np.float32)})
    ms_ae  = bench(f'{OUT}/light_asd_aud_enc.onnx', {'aud': np.random.randn(1, wt*4, 13).astype(np.float32)})
    ms_af  = bench(f'{OUT}/light_asd_av_fuse.onnx', {'aud_emb': np.random.randn(1, wt, 128).astype(np.float32), 'vis_emb': np.random.randn(1, wt, 128).astype(np.float32)})
    print(f'  W={wt:2d} | av_head={ms_avh:5.2f} ms | aud_enc={ms_ae:5.2f} ms | av_fuse={ms_af:4.2f} ms')

# Also check total monolithic AV W=16 time on this CPU for ratio!
class MonoAV(nn.Module):
    def __init__(self, m, lav): super().__init__(); self.m=m; self.fc=lav.FC
    def forward(self, aud, vis):
        lg = self.fc(self.m.GRU(self.m.forward_audio_frontend(aud) + self.m.forward_visual_frontend(vis))[:, -1, :])
        return lg[:, 1] - lg[:, 0]
export_ox(MonoAV(m, lav).eval(), (torch.zeros(1, 64, 13), torch.zeros(1, 16, 112, 112)), '/tmp/mono_av.onnx',
          ['aud', 'vis'], ['logit'], {'aud': {0: 'b', 1: 'at'}, 'vis': {0: 'b', 1: 't'}, 'logit': {0: 'b'}})
ms_mono = bench('/tmp/mono_av.onnx', {'aud': np.random.randn(1, 64, 13).astype(np.float32), 'vis': np.random.randn(1, 16, 112, 112).astype(np.float32)})
print(f'  MONO AV W=16: {ms_mono:6.2f} ms')

# Verify split vs mono numerical equivalence
s_ve = ort.InferenceSession(f'{OUT}/light_asd_vis_enc.onnx', providers=['CPUExecutionProvider'])
s_ah = ort.InferenceSession(f'{OUT}/light_asd_av_head.onnx', providers=['CPUExecutionProvider'])
s_mo = ort.InferenceSession('/tmp/mono_av.onnx', providers=['CPUExecutionProvider'])
vt = np.random.randn(1, 16, 112, 112).astype(np.float32)*40+128
at = np.random.randn(1, 64, 13).astype(np.float32)
ref = float(s_mo.run(None, {'aud': at, 'vis': vt})[0][0])
got = float(s_ah.run(None, {'aud': at, 'vis_emb': s_ve.run(None, {'vis': vt})[0]})[0][0])
print(f'  Split vs Mono AV max_diff={abs(ref-got):.2e}')
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 22b. CPU `Light-ASD` Split Export & Temporal Coupling Benchmark\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/22b_asd_split_cpu.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
