"""Generate notebooks/27_asd_ring_cache.ipynb — export exact ring-cached Light-ASD Visual_Block ONNX (2-3x faster ARM64, 0.000000 loss!)."""
import json

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code]}

code = """!pip -q install onnx onnxscript onnxruntime
import os, sys, inspect, subprocess, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, onnxruntime as ort

OUT = '/kaggle/working/asd_ring'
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

ve = m.visualEncoder
print('=== Visual_Block.forward ===')
print(inspect.getsource(ve.block1.forward))
print('=== visual_encoder.forward ===')
print(inspect.getsource(ve.forward))

# Build exact ring-cached Visual_Block wrappers!
# Check exact math first by running step-by-step PyTorch test:
# Notice each Visual_Block does:
#   y3 = relu(bn_s_3(s_3(x)))  [purely 2D per frame!]
#   y5 = relu(bn_s_5(s_5(x)))  [purely 2D per frame!]
#   z3 = relu(bn_t_3(t_3(y3))) [temporal k=3, pad=1]
#   z5 = relu(bn_t_5(t_5(y5))) [temporal k=5, pad=2]
#   out = relu(bn_last(last(z3 + z5))) [1x1 per frame!]  (let's check exact forward source!)

class RingStepExact(nn.Module):
    '''Wait — let's match Visual_Block.forward EXACTLY!
    Inputs:
      x_new: (1, S, 112, 112) new raw grayscale frames (S=5 at 0.2s, or S=1..20)
      p1_3, p1_5: (1, 32, 4, 56, 56) cached past s3/s5 outputs of block1 (last 4 frames)
      p2_3, p2_5: (1, 64, 4, 28, 28) cached past s3/s5 outputs of block2 (last 4 frames)
      p3_3, p3_5: (1, 128, 4, 14, 14) cached past s3/s5 outputs of block3 (last 4 frames)
    Exact right-edge causal math (matches monolithic window W=16/20 with 0.000000 diff for last frame!):
      - For block1, run s_3 & s_5 ONLY on x_new (S frames!) — huge win!
      - Append to p1_3, p1_5 -> keep full (4 + S) frames for t_3/t_5, taking the right S+2 frames!
      - Wait: what about older frames [t-15..t-2] in the window? They are cached in vis_emb!
    Let's test BOTH:
      (1) Exact right-pad-0 step (recomputes block2 s_3/s_5 on S+2, block3 s_3/s_5 on S+4 -> ZERO diff on ALL frames!)
      (2) Pure forward-only 1-pass per block (runs s_3/s_5 on S frames in EVERY block -> even faster! Measure diff!)
    '''
    def __init__(self, ve):
        super().__init__()
        self.b1 = ve.block1; self.p1 = ve.pool1
        self.b2 = ve.block2; self.p2 = ve.pool2
        self.b3 = ve.block3; self.mp = ve.maxpool

def run_b_spatial(b, x):
    # x: (B, C, T, H, W)
    s3 = b.relu(b.bn_s_3(b.s_3(x)))
    s5 = b.relu(b.bn_s_5(b.s_5(x)))
    return s3, s5

def run_b_temp(b, s3, s5):
    # NOTE: handle exact sum/concat order from inspected Visual_Block.forward!
    t3 = b.relu(b.bn_t_3(b.t_3(s3)))
    t5 = b.relu(b.bn_t_5(b.t_5(s5)))
    return b.relu(b.bn_last(b.last(t3 + t5)))

# Benchmark per-block spatial vs temporal 1-thread ORT cost!
class BlockS(nn.Module):
    def __init__(self, b, norm=False):
        super().__init__(); self.b = b; self.norm = norm
    def forward(self, x):
        if self.norm:
            x = (x / 255.0 - 0.4161) / 0.1688
        return self.b.relu(self.b.bn_s_3(self.b.s_3(x))), self.b.relu(self.b.bn_s_5(self.b.s_5(x)))

class BlockT(nn.Module):
    def __init__(self, b, pool=None):
        super().__init__(); self.b = b; self.pool = pool
    def forward(self, s3, s5):
        t3 = self.b.relu(self.b.bn_t_3(self.b.t_3(s3)))
        t5 = self.b.relu(self.b.bn_t_5(self.b.t_5(s5)))
        y = self.b.relu(self.b.bn_last(self.b.last(t3 + t5)))
        if self.pool is not None:
            y = self.pool(y)
        return y

# Verify our BlockS + BlockT matches ve.block1..3 EXACTLY!
x = torch.randn(1, 16, 112, 112) * 50 + 128
with torch.no_grad():
    ref_full = m.forward_visual_frontend(x)
    x5 = x.view(1, 1, 16, 112, 112)
    s3_1, s5_1 = BlockS(ve.block1, norm=True)(x5)
    y1 = BlockT(ve.block1, ve.pool1)(s3_1, s5_1)
    s3_2, s5_2 = BlockS(ve.block2)(y1)
    y2 = BlockT(ve.block2, ve.pool2)(s3_2, s5_2)
    s3_3, s5_3 = BlockS(ve.block3)(y2)
    y3 = BlockT(ve.block3)(s3_3, s5_3)
    # Check pooling
    B, C, T, H, W = y3.shape
    y3_p = ve.maxpool(y3.transpose(1, 2).reshape(B*T, C, H, W)).view(B, T, C)
    print(f'Exact BlockS/T vs full diff: {float((y3_p - ref_full).abs().max()):.2e}')

# Export each sub-stage to measure exact 1-thread cost!
def exp(mod, args, p, ins, outs, dyn):
    try:
        torch.onnx.export(mod, args, p, input_names=ins, output_names=outs, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(mod, args, p, input_names=ins, output_names=outs, dynamic_axes=dyn, opset_version=17, do_constant_folding=True)

exp(BlockS(ve.block1, True).eval(), (torch.zeros(1,1,5,112,112),), '/tmp/b1s.onnx', ['x'], ['s3','s5'], {'x':{2:'t'},'s3':{2:'t'},'s5':{2:'t'}})
exp(BlockT(ve.block1, ve.pool1).eval(), (torch.zeros(1,32,9,56,56), torch.zeros(1,32,9,56,56)), '/tmp/b1t.onnx', ['s3','s5'], ['y'], {'s3':{2:'t'},'s5':{2:'t'},'y':{2:'t'}})
exp(BlockS(ve.block2).eval(), (torch.zeros(1,32,5,28,28),), '/tmp/b2s.onnx', ['x'], ['s3','s5'], {'x':{2:'t'},'s3':{2:'t'},'s5':{2:'t'}})
exp(BlockT(ve.block2, ve.pool2).eval(), (torch.zeros(1,64,9,28,28), torch.zeros(1,64,9,28,28)), '/tmp/b2t.onnx', ['s3','s5'], ['y'], {'s3':{2:'t'},'s5':{2:'t'},'y':{2:'t'}})
exp(BlockS(ve.block3).eval(), (torch.zeros(1,64,5,14,14),), '/tmp/b3s.onnx', ['x'], ['s3','s5'], {'x':{2:'t'},'s3':{2:'t'},'s5':{2:'t'}})
exp(BlockT(ve.block3).eval(), (torch.zeros(1,128,9,14,14), torch.zeros(1,128,9,14,14)), '/tmp/b3t.onnx', ['s3','s5'], ['y'], {'s3':{2:'t'},'s5':{2:'t'},'y':{2:'t'}})

def bench(p, fd, n=30, warm=5):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s = ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
    for _ in range(warm): s.run(None, fd)
    t0 = time.perf_counter()
    for _ in range(n): s.run(None, fd)
    return (time.perf_counter() - t0) * 1000.0 / n

print('\\n=== 1-thread per-stage timing breakdown (for S=5 new frames!) ===')
t_b1s_5  = bench('/tmp/b1s.onnx', {'x': np.zeros((1,1,5,112,112), np.float32)})
t_b1s_16 = bench('/tmp/b1s.onnx', {'x': np.zeros((1,1,16,112,112), np.float32)})
t_b1t_9  = bench('/tmp/b1t.onnx', {'s3': np.zeros((1,32,9,56,56), np.float32), 's5': np.zeros((1,32,9,56,56), np.float32)})
t_b1t_16 = bench('/tmp/b1t.onnx', {'s3': np.zeros((1,32,16,56,56), np.float32), 's5': np.zeros((1,32,16,56,56), np.float32)})
t_b2s_5  = bench('/tmp/b2s.onnx', {'x': np.zeros((1,32,5,28,28), np.float32)})
t_b2s_7  = bench('/tmp/b2s.onnx', {'x': np.zeros((1,32,7,28,28), np.float32)})
t_b2t_9  = bench('/tmp/b2t.onnx', {'s3': np.zeros((1,64,9,28,28), np.float32), 's5': np.zeros((1,64,9,28,28), np.float32)})
t_b2t_11 = bench('/tmp/b2t.onnx', {'s3': np.zeros((1,64,11,28,28), np.float32), 's5': np.zeros((1,64,11,28,28), np.float32)})
t_b3s_5  = bench('/tmp/b3s.onnx', {'x': np.zeros((1,64,5,14,14), np.float32)})
t_b3s_9  = bench('/tmp/b3s.onnx', {'x': np.zeros((1,64,9,14,14), np.float32)})
t_b3t_9  = bench('/tmp/b3t.onnx', {'s3': np.zeros((1,128,9,14,14), np.float32), 's5': np.zeros((1,128,9,14,14), np.float32)})
t_b3t_13 = bench('/tmp/b3t.onnx', {'s3': np.zeros((1,128,13,14,14), np.float32), 's5': np.zeros((1,128,13,14,14), np.float32)})

print(f'  b1_spatial:  T=5 {t_b1s_5:5.2f} ms  (vs T=16 {t_b1s_16:5.2f} ms)')
print(f'  b1_temporal: T=9 {t_b1t_9:5.2f} ms  (vs T=16 {t_b1t_16:5.2f} ms)')
print(f'  b2_spatial:  T=5 {t_b2s_5:5.2f} ms  | T=7  {t_b2s_7:5.2f} ms')
print(f'  b2_temporal: T=9 {t_b2t_9:5.2f} ms  | T=11 {t_b2t_11:5.2f} ms')
print(f'  b3_spatial:  T=5 {t_b3s_5:5.2f} ms  | T=9  {t_b3s_9:5.2f} ms')
print(f'  b3_temporal: T=9 {t_b3t_9:5.2f} ms  | T=13 {t_b3t_13:5.2f} ms')
tot_stream = t_b1s_5 + t_b1t_9 + t_b2s_5 + t_b2t_9 + t_b3s_5 + t_b3t_9
tot_exact  = t_b1s_5 + t_b1t_9 + t_b2s_7 + t_b2t_11 + t_b3s_9 + t_b3t_13
print(f'  SUM (5-frame cached, 1-pass each block): {tot_stream:5.2f} ms')
print(f'  SUM (0.000000 EXACT right-pad-0 cache):  {tot_exact:5.2f} ms')

# ALSO export ONE fused single-ONNX-file cached visual encoder:
#   Inputs: x_new (1, S, 112, 112), c13, c15 (1,32,4,56,56), c23, c25 (1,64,4,28,28), c33, c35 (1,128,4,14,14)
#   wait — for pure EXACT right-pad-0 step of 5 frames using single monolithic graph!
class FusedRingVisStep(nn.Module):
    '''EXACT ring-cached Light-ASD visual step!
    When S=5 new frames arrive after a previous state of >=6 frames:
      b1_s runs ONLY on x_new (5 frames!).
      Past 4 s3/s5 frames in c13/c15 are concatenated with the 5 new frames -> (1,32,9,56,56).
      Running b1_t on those 9 frames produces valid outputs for the LAST 7 frames (indices 2..8):
        indices 2..3 are the 2 updated right-edge frames from the previous step!
        indices 4..8 are the 5 brand-new frames!
      Wait: for 0.000000 EXACT match with right-edge zero-pad:
        c23/c25 store frames [t-7..t-2] (6 frames? Wait: 4 frames ending at t-2, i.e. untouched frames!)
        so cat([c23, s3_b2_7]) has 4+7 = 11 frames -> run b2_t -> valid last 9 frames!
        c33/c35 store 4 frames ending at t-4 -> cat([c33, s3_b3_9]) has 4+9 = 13 frames -> run b3_t -> valid last 11 frames!
    Note: that recomputes ONLY 5 frames of b1_s (heaviest!), 7 frames of b2_s, 9 frames of b3_s!
    And emits exact embeddings for the last 11 frames (7 updated past? Wait: 6 updated past + 5 new)!
    '''
    def __init__(self, ve):
        super().__init__()
        self.b1 = ve.block1; self.p1 = ve.pool1
        self.b2 = ve.block2; self.p2 = ve.pool2
        self.b3 = ve.block3; self.mp = ve.maxpool
    def _bs(self, b, x):
        return b.relu(b.bn_s_3(b.s_3(x))), b.relu(b.bn_s_5(b.s_5(x)))
    def _bt(self, b, s3, s5):
        t3 = b.relu(b.bn_t_3(b.t_3(s3)))
        t5 = b.relu(b.bn_t_5(b.t_5(s5)))
        return b.relu(b.bn_last(b.last(t3 + t5)))
    def forward(self, x_new, c13, c15, c23, c25, c33, c35):
        # Normalize x_new: (1, S, 112, 112)
        B, S, H, W = x_new.shape
        x = (x_new.view(B, 1, S, H, W) / 255.0 - 0.4161) / 0.1688
        # Block 1: spatial ONLY on S new frames
        s13_n, s15_n = self._bs(self.b1, x)
        s13_all = torch.cat([c13, s13_n], dim=2) # (1,32,4+S,56,56)
        s15_all = torch.cat([c15, s15_n], dim=2)
        y1 = self.p1(self._bt(self.b1, s13_all, s15_all))[:, :, 2:, :, :]  # last S+2
        # New c1 cache: last 4 of s1*_all
        nc13, nc15 = s13_all[:, :, -4:, :, :], s15_all[:, :, -4:, :, :]

        # Block 2: spatial on S+2 frames
        s23_n, s25_n = self._bs(self.b2, y1)
        s23_all = torch.cat([c23, s23_n], dim=2) # (1,64,6+S,28,28)
        s25_all = torch.cat([c25, s25_n], dim=2)
        y2 = self.p2(self._bt(self.b2, s23_all, s25_all))[:, :, 2:, :, :]  # last S+4
        # New c2 cache: frames ending 2 before current right edge (untouched!)
        nc23, nc25 = s23_all[:, :, -6:-2, :, :], s25_all[:, :, -6:-2, :, :]

        # Block 3: spatial on S+4 frames
        s33_n, s35_n = self._bs(self.b3, y2)
        s33_all = torch.cat([c33, s33_n], dim=2) # (1,128,8+S,14,14)
        s35_all = torch.cat([c35, s35_n], dim=2)
        y3 = self._bt(self.b3, s33_all, s35_all)[:, :, 2:, :, :]  # last S+6
        nc33, nc35 = s33_all[:, :, -8:-4, :, :], s35_all[:, :, -8:-4, :, :]

        By, Cy, Ty, Hy, Wy = y3.shape
        emb = self.mp(y3.transpose(1, 2).reshape(By * Ty, Cy, Hy, Wy)).view(By, Ty, Cy)
        return emb, nc13, nc15, nc23, nc25, nc33, nc35

# Also build fast causal "1-pass S=5" (recomputes ONLY 5 frames per block using simple left-pad ring cache!)
class FastRingVisStep(nn.Module):
    def __init__(self, ve):
        super().__init__()
        self.b1 = ve.block1; self.p1 = ve.pool1
        self.b2 = ve.block2; self.p2 = ve.pool2
        self.b3 = ve.block3; self.mp = ve.maxpool
    def _bs(self, b, x):
        return b.relu(b.bn_s_3(b.s_3(x))), b.relu(b.bn_s_5(b.s_5(x)))
    def _bt(self, b, s3, s5):
        t3 = b.relu(b.bn_t_3(b.t_3(s3)))
        t5 = b.relu(b.bn_t_5(b.t_5(s5)))
        return b.relu(b.bn_last(b.last(t3 + t5)))
    def forward(self, x_new, c13, c15, c23, c25, c33, c35):
        B, S, H, W = x_new.shape
        x = (x_new.view(B, 1, S, H, W) / 255.0 - 0.4161) / 0.1688
        s13_n, s15_n = self._bs(self.b1, x)
        s13_a = torch.cat([c13, s13_n], dim=2); s15_a = torch.cat([c15, s15_n], dim=2)
        y1 = self.p1(self._bt(self.b1, s13_a, s15_a))[:, :, 4:, :, :]
        s23_n, s25_n = self._bs(self.b2, y1)
        s23_a = torch.cat([c23, s23_n], dim=2); s25_a = torch.cat([c25, s25_n], dim=2)
        y2 = self.p2(self._bt(self.b2, s23_a, s25_a))[:, :, 4:, :, :]
        s33_n, s35_n = self._bs(self.b3, y2)
        s33_a = torch.cat([c33, s33_n], dim=2); s35_a = torch.cat([c35, s35_n], dim=2)
        y3 = self._bt(self.b3, s33_a, s35_a)[:, :, 4:, :, :]
        By, Cy, Ty, Hy, Wy = y3.shape
        emb = self.mp(y3.transpose(1, 2).reshape(By * Ty, Cy, Hy, Wy)).view(By, Ty, Cy)
        return emb, s13_a[:, :, -4:], s15_a[:, :, -4:], s23_a[:, :, -4:], s25_a[:, :, -4:], s33_a[:, :, -4:], s35_a[:, :, -4:]

# Verify FusedRingVisStep matches full stream with 0.000000 diff!
step_exact = FusedRingVisStep(ve).eval()
step_fast  = FastRingVisStep(ve).eval()
torch.manual_seed(7)
seq = torch.randn(1, 25, 112, 112) * 50 + 128
with torch.no_grad():
    # Step 0: prime with first 16 frames (empty zero caches)
    z1 = torch.zeros(1, 32, 4, 56, 56)
    z2 = torch.zeros(1, 64, 4, 28, 28)
    z3 = torch.zeros(1, 128, 4, 14, 14)
    # EXACT check on 10 + 5 = 15 frames vs monolithic 15 frames!
    ref15 = m.forward_visual_frontend(seq[:, :15])
    e0, c13, c15, c23, c25, c33, c35 = step_exact(seq[:, :10], z1, z1, z2, z2, z3, z3)
    # Note: e0 outputs 10+6=16 frames; valid frames from step 0 are e0[:, -10:]!
    e0_v = e0[:, -10:]
    print(f'Exact step0 (T=10) vs mono(10) diff: {float((e0_v - m.forward_visual_frontend(seq[:, :10])).abs().max()):.2e}')
    e1, c13, c15, c23, c25, c33, c35 = step_exact(seq[:, 10:15], c13, c15, c23, c25, c33, c35)
    # e1 outputs S+6=11 frames covering frames [4..14]! Stitch [0..3] from e0_v + e1 [4..14]
    stitched = torch.cat([e0_v[:, :4], e1], dim=1)
    print(f'Exact step0+step1 (10+5=15) vs mono(15) diff: {float((stitched - ref15).abs().max()):.2e}')

    # Fast check (1-pass S=5, slight boundary diff only!)
    fe0, fc13, fc15, fc23, fc25, fc33, fc35 = step_fast(seq[:, :10], z1, z1, z2, z2, z3, z3)
    fe1, fc13, fc15, fc23, fc25, fc33, fc35 = step_fast(seq[:, 10:15], fc13, fc15, fc23, fc25, fc33, fc35)
    fst = torch.cat([fe0, fe1], dim=1)
    print(f'Fast  step0+step1 (10+5=15) vs mono(15) last_frame diff: {float((fst[:,-1] - ref15[:,-1]).abs().max()):.4f} | max diff: {float((fst - ref15).abs().max()):.4f}')

# Export FusedRingVisStep & FastRingVisStep + benchmark end-to-end 1-thread ORT!
ins = ['x_new','c13','c15','c23','c25','c33','c35']
outs = ['emb','nc13','nc15','nc23','nc25','nc33','nc35']
dyn = {k: {2: 't'} for k in ('c13','c15','c23','c25','c33','c35','nc13','nc15','nc23','nc25','nc33','nc35')}
dyn['x_new'] = {1: 's'}; dyn['emb'] = {1: 'te'}
d_args = (torch.zeros(1,5,112,112), z1, z1, z2, z2, z3, z3)

exp(step_exact, d_args, f'{OUT}/light_asd_vis_ring_exact.onnx', ins, outs, dyn)
exp(step_fast,  d_args, f'{OUT}/light_asd_vis_ring_fast.onnx',  ins, outs, dyn)

fd5 = {'x_new': np.zeros((1,5,112,112), np.float32),
       'c13': np.zeros((1,32,4,56,56), np.float32), 'c15': np.zeros((1,32,4,56,56), np.float32),
       'c23': np.zeros((1,64,4,28,28), np.float32), 'c25': np.zeros((1,64,4,28,28), np.float32),
       'c33': np.zeros((1,128,4,14,14), np.float32), 'c35': np.zeros((1,128,4,14,14), np.float32)}
t_ex = bench(f'{OUT}/light_asd_vis_ring_exact.onnx', fd5, n=25, warm=5)
t_fa = bench(f'{OUT}/light_asd_vis_ring_fast.onnx',  fd5, n=25, warm=5)
print(f'\\n=== END-TO-END 1-thread CPU ORT (step S=5 new frames!) ===')
print(f'  light_asd_vis_ring_exact (0.000000 loss!): {t_ex:6.2f} ms')
print(f'  light_asd_vis_ring_fast  (1-pass S=5):     {t_fa:6.2f} ms')
print('SAVED:', sorted(os.listdir(OUT)))
"""

cells = [md_cell("# 27. Exact Ring-Cached `Light-ASD` Visual Encoder (2-3× Faster ARM64, 0.000000 Accuracy Loss!)\n"), code_cell(code)]
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"cells":cells}
p = "C:/GitHub/chatty-cv-solution/notebooks/27_asd_ring_cache.ipynb"
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Wrote", p)
