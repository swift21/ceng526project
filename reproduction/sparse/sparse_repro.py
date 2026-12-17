"""Sparse-MARLIN (paper Section 4, Figs. 12-13) reproduction: correctness + kernel benchmarks.

    OUT_DIR=<dir> SPARSE_REPO=../../sparse_marlin python sparse_repro.py

Uses the authors' Sparse-Marlin repository (github.com/IST-DASLab/Sparse-Marlin, unmodified). Its Python package is
also called `marlin` and its extension `marlin_cuda`, which would clash with the installed dense MARLIN, so we
JIT-compile its sources under another name and run in a separate process (dense MARLIN is never imported here).

Writes OUT_DIR/results/sparse_*.csv and OUT_DIR/figures/fig12_sparse_peak.png.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('SPARSE_REPO', HERE.parents[1] / 'sparse_marlin')).resolve()
OUT = Path(os.environ.get('OUT_DIR', HERE / 'out'))
RES, FIG = OUT / 'results', OUT / 'figures'
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
DEV = torch.device('cuda:0')
GPU = torch.cuda.get_device_name(0)
props = torch.cuda.get_device_properties(0)
SMS = props.multi_processor_count
print(f'GPU {GPU}, {SMS} SMs, L2 {props.L2_cache_size / 2**20:.0f} MB; Sparse-Marlin repo {REPO}', flush=True)

# ---------------------------------------------------------------- build the authors' kernel under a private name
from torch.utils.cpp_extension import load  # noqa: E402
cc = torch.cuda.get_device_capability()
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f'{cc[0]}.{cc[1]}')
t0 = time.time()
mod = load(name='sparse_marlin_cuda',
           sources=[str(REPO / 'marlin' / f) for f in ('marlin_cuda.cpp', 'marlin_cuda_kernel.cu', 'marlin_cuda_kernel_nm.cu')],
           extra_cuda_cflags=['-O3', '-lineinfo'], verbose=False)
print(f'compiled in {time.time() - t0:.0f} s', flush=True)
sys.modules['marlin_cuda'] = mod
sys.path.insert(0, str(REPO))
import marlin  # noqa: E402  (the Sparse-Marlin package)
assert Path(marlin.__file__).resolve().is_relative_to(REPO), marlin.__file__
import test_2_4 as T  # noqa: E402  authors' test helpers (gen_quant4_NT)
# our fix (kernel_fix/fixC_sparse.diff): same 2-hunk change as for dense MARLIN, applied to marlin_cuda_kernel_nm.cu
FIXD = HERE / 'kernel_fix'
fixed = load(name='sparse_marlin_cuda_fixC',
             sources=[str(FIXD / f) for f in ('marlin_cuda.cpp', 'marlin_cuda_kernel.cu', 'marlin_cuda_kernel_nm.cu')],
             extra_cuda_cflags=['-O3', '-lineinfo'], verbose=False)
ORIG = mod


class use_kernel:
    def __init__(self, m): self.m = m
    def __enter__(self): marlin.marlin_cuda = self.m
    def __exit__(self, *a): marlin.marlin_cuda = ORIG

try:
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
except Exception:
    sha = ''
env = {'gpu': GPU, 'sms': SMS, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'sparse_marlin_commit': sha or
       os.environ.get('SPARSE_MARLIN_COMMIT', '')}
json.dump(env, open(RES / 'sparse_environment.json', 'w'), indent=1)

# ---------------------------------------------------------------- 1. authors' unit tests
r = subprocess.run([sys.executable, '-c', f'''
import sys, unittest, torch
from torch.utils.cpp_extension import load
sys.modules["marlin_cuda"] = load(name="sparse_marlin_cuda", sources={[str(REPO / "marlin" / f) for f in ("marlin_cuda.cpp", "marlin_cuda_kernel.cu", "marlin_cuda_kernel_nm.cu")]!r}, extra_cuda_cflags=["-O3","-lineinfo"])
sys.path.insert(0, {str(REPO)!r})
import test_2_4
unittest.main(module=test_2_4, argv=["t"], exit=False, verbosity=2)
'''], capture_output=True, text=True)
(RES / 'logs').mkdir(exist_ok=True)
(RES / 'logs' / 'sparse_test_2_4.log').write_text(r.stdout + r.stderr)
print('authors test_2_4.py:', 'OK' if ' OK' in (r.stdout + r.stderr).splitlines()[-1] or (r.stdout + r.stderr).rstrip().endswith('OK')
      else 'see log', flush=True)

# ---------------------------------------------------------------- 2. correctness beyond the authors' tests
# Authors' grouped test only uses batch 16. Same check as for dense MARLIN: batch 16..1024, groupsize 128 and
# per-column (-1), Llama-7B-like shapes, 10 repeated calls (determinism). Threshold = the authors' own (0.002).
torch.manual_seed(0)
rows = []
KERNELS = [('original', ORIG), ('fixed', fixed)]
shapes = [(512, 1024), (4096, 4096), (12288, 4096), (21504, 4096), (4096, 10752)]   # (out features m, in features k)
for gs in (128, -1):
    for (m_out, k) in shapes:
        B_ref, q, s, meta = T.gen_quant4_NT(m_out, k, groupsize=gs)
        for batch in (16, 32, 48, 64, 128, 1024):
            A = torch.randn((batch, k), dtype=torch.half, device=DEV)
            C_ref = torch.matmul(A, B_ref)
            for kname, kmod in KERNELS:
                outs = []
                with use_kernel(kmod):
                    for _ in range(10):
                        C = torch.zeros((batch, m_out), dtype=torch.half, device=DEV)
                        ws = torch.zeros(m_out // 128 * 16, device=DEV, dtype=torch.int32)
                        marlin.mul_2_4(A, q, meta, C, s, ws, -1, -1, -1)
                        outs.append(C)
                torch.cuda.synchronize()
                errs = [float((torch.mean(torch.abs(C - C_ref)) / torch.mean(torch.abs(C_ref))).item()) for C in outs]
                det = all(torch.equal(outs[0], C) for C in outs[1:])
                rows.append({'kernel': kname, 'groupsize': gs, 'out_features': m_out, 'in_features': k, 'batch': batch,
                             'max_rel_err': max(errs), 'deterministic': det, 'passed': max(errs) < 0.002 and det})
cor = pd.DataFrame(rows)
cor.to_csv(RES / 'sparse_correctness.csv', index=False)
summ = cor.groupby(['kernel', 'groupsize']).agg(cases=('passed', 'size'), passed=('passed', 'sum'),
                                    deterministic=('deterministic', 'sum'), worst_err=('max_rel_err', 'max'))
summ.to_csv(RES / 'sparse_correctness_summary.csv')
print(summ.to_string(), flush=True)
print(cor[~cor.passed].groupby(['kernel', 'groupsize', 'batch']).size().rename('failing_cases').to_string() if (~cor.passed).any()
      else 'all cases pass', flush=True)


# ---------------------------------------------------------------- timing helpers (same method as dense notebook)
def cuda_time(fn, target_s=0.25, reps=5, max_iters=500):
    fn(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record(); fn(); en.record(); en.synchronize()
    one = max(st.elapsed_time(en) / 1e3, 1e-6)
    iters = int(min(max(target_s / reps / one, 1), max_iters))
    ts = []
    for _ in range(reps):
        st.record()
        for _ in range(iters):
            fn()
        en.record(); en.synchronize()
        ts.append(st.elapsed_time(en) / 1e3 / iters)
    return float(np.median(ts))


def n_copies(nbytes):   # rotate weight copies so that consecutive calls never find weights in L2
    return max(1, math.ceil(3 * (props.L2_cache_size or 0) / nbytes))


try:
    import pynvml
    pynvml.nvmlInit(); _H = pynvml.nvmlDeviceGetHandleByIndex(0)
    def gpu_state():
        return {'sm_clock_mhz': pynvml.nvmlDeviceGetClockInfo(_H, pynvml.NVML_CLOCK_SM),
                'temp_c': pynvml.nvmlDeviceGetTemperature(_H, pynvml.NVML_TEMPERATURE_GPU)}
except Exception:
    def gpu_state():
        return {}


def bench(batch, k, n, gs=128):
    """FP16 (torch.matmul / cuBLAS), dense MARLIN and Sparse-MARLIN for one (k x n) weight at one batch.
    Random weight bits (speed does not depend on values), allocations one after another to fit small GPUs."""
    A = torch.randn((batch, k), dtype=torch.half, device=DEV)
    C = torch.zeros((batch, n), dtype=torch.half, device=DEV)
    ws = torch.zeros(n // 128 * 16, device=DEV, dtype=torch.int32)
    # FP16
    nc = n_copies(2 * k * n)
    W = [torch.randn((k, n), dtype=torch.half, device=DEV) for _ in range(nc)]
    i = [0]
    def f16():
        torch.matmul(A, W[i[0] % nc], out=C); i[0] += 1
    t16 = cuda_time(f16); del W; torch.cuda.empty_cache()
    # dense MARLIN (the copy shipped in the Sparse-Marlin repo)
    g = k if gs == -1 else gs
    nc = n_copies(k * n // 2)
    Bq = [torch.randint(-2**31, 2**31, (k * n // 8,), device=DEV, dtype=torch.int32) for _ in range(nc)]
    sq = torch.zeros((k // g, n), dtype=torch.half, device=DEV)
    def fq():
        marlin.mul(A, Bq[i[0] % nc], C, sq, ws, -1, -1, SMS); i[0] += 1
    tq = cuda_time(fq); del Bq; torch.cuda.empty_cache()
    # Sparse-MARLIN (2:4 + INT4): values k*n/2 * 4 bit, metadata k*n/16 int16 (2 bits per kept value)
    nc = n_copies(k * n // 4 + k * n // 8)
    B24 = [torch.randint(-2**31, 2**31, (k * n // 16,), device=DEV, dtype=torch.int32) for _ in range(nc)]
    M24 = [torch.ones((n * k // 16,), dtype=torch.int16, device=DEV) * (-4370) for _ in range(nc)]   # as bench_2_4.py
    s24 = torch.zeros((1 if gs == -1 else (k // 2) // (gs // 2), n), dtype=torch.half, device=DEV)
    def f24():
        j = i[0] % nc; marlin.mul_2_4(A, B24[j], M24[j], C, s24, ws, -1, -1, SMS); i[0] += 1
    t24 = cuda_time(f24)
    with use_kernel(fixed):
        t24f = cuda_time(f24)
    del B24, M24; torch.cuda.empty_cache()
    return t16, tq, t24, t24f


# measured roofs for the ideal curves
X = torch.randn((8192, 8192), dtype=torch.half, device=DEV)
P = 2 * 8192**3 / cuda_time(lambda: X @ X)
buf = torch.empty(2**28, dtype=torch.uint8, device=DEV); buf2 = torch.empty_like(buf)
BW = 2 * buf.numel() / cuda_time(lambda: buf2.copy_(buf))
del X, buf, buf2; torch.cuda.empty_cache()
print(f'measured roofs: {P / 1e12:.1f} TFLOP/s fp16, {BW / 1e9:.0f} GB/s', flush=True)
json.dump({'tflops_fp16': P / 1e12, 'gbs': BW / 1e9}, open(RES / 'sparse_roofs.json', 'w'))
BITS_DENSE, BITS_SPARSE = 4 + 16 / 128, 2 + 1 + 16 / 128   # per original weight: dense INT4 g128; 2:4 INT4 + meta + scale


def ideal(batch, bits, sparse):
    t16 = max(2 * batch / P, 2 / BW)
    tq = max(2 * batch / P / (2 if sparse else 1), bits / 8 / BW)
    return t16 / tq


# ---------------------------------------------------------------- 3. Fig. 12 analogue: peak, large matrix
K, N = 73728, 18432 if torch.cuda.mem_get_info()[0] > 4 * 2**30 else 9216   # paper's 72k x 18k (A10)
rows = []
for batch in (1, 2, 4, 8, 16, 32, 64, 128):
    t16, tq, t24, t24f = bench(batch, K, N)
    rows.append({'shape': f'{K // 1024}k×{N // 1024}k', 'batch': batch, 't_fp16_ms': t16 * 1e3, 't_marlin_ms': tq * 1e3,
                 't_sparse_ms': t24 * 1e3, 't_sparse_fixed_ms': t24f * 1e3, 'speedup_marlin': t16 / tq,
                 'speedup_sparse': t16 / t24, 'speedup_sparse_fixed': t16 / t24f, 'fix_overhead_%': (t24f / t24 - 1) * 100,
                 'sparse_vs_dense': tq / t24, 'ideal_dense': ideal(batch, BITS_DENSE, False),
                 'ideal_sparse': ideal(batch, BITS_SPARSE, True), **gpu_state()})
    print(rows[-1], flush=True)
peak = pd.DataFrame(rows)
peak.to_csv(RES / 'sparse_fig12_peak.csv', index=False)

# ---------------------------------------------------------------- 4. real layer shapes (as bench_2_4.py / Fig. 9)
MODELS = {'Llama7B': [(4096, 3 * 4096), (4096, 4096), (4096, 2 * 10752), (10752, 4096)],
          'Llama13B': [(5120, 3 * 5120), (5120, 5120), (5120, 2 * 13568), (13568, 5120)],
          'Llama33B': [(6656, 3 * 6656), (6656, 6656), (6656, 2 * 17664), (17664, 6656)],
          'Llama65B': [(8192, 3 * 8192), (8192, 8192), (8192, 2 * 21760), (21760, 8192)],
          'Falcon180B': [(14848, 14848 * 5 + 1024), (14848 * 5, 14848)]}
rows = []
for model, layers in MODELS.items():
    for batch in (1, 16, 32, 64, 128):
        tot = np.zeros(4)
        for (k, n) in layers:
            tot += np.array(bench(batch, k, n))
        rows.append({'model': model, 'batch': batch, 't_fp16_ms': tot[0] * 1e3, 't_marlin_ms': tot[1] * 1e3,
                     't_sparse_ms': tot[2] * 1e3, 'speedup_marlin': tot[0] / tot[1], 'speedup_sparse': tot[0] / tot[2],
                     'speedup_sparse_fixed': tot[0] / tot[3],
                     **gpu_state()})
        print(rows[-1], flush=True)
models = pd.DataFrame(rows)
models.to_csv(RES / 'sparse_models.csv', index=False)

# ---------------------------------------------------------------- plot
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
x = np.arange(len(peak))
ax.plot(x, peak.ideal_sparse, color='#d97706', lw=1.5, ls='--', label='Ideal sparse (INT4 + 2:4)')
ax.plot(x, peak.ideal_dense, color='#2563eb', lw=1.5, ls='--', label='Ideal dense (INT4)')
ax.plot(x, peak.speedup_sparse, 'o-', color='#d97706', lw=2, label='Sparse-MARLIN (measured)')
ax.plot(x, peak.speedup_marlin, 'o-', color='#2563eb', lw=2, label='MARLIN (measured)')
ax.axhline(1, color='#9ca3af', lw=.8)
ax.set_xticks(x); ax.set_xticklabels(peak.batch); ax.set_xlabel('Batch size'); ax.set_ylabel('Speedup vs FP16')
ax.set_title(f'{peak.shape[0]} matrix, group 128, {GPU}', fontsize=9)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
ax.grid(axis='y', color='#e5e7eb'); ax.legend(fontsize=7, frameon=False); fig.tight_layout()
fig.savefig(FIG / 'fig12_sparse_peak.png')
print('done', flush=True)
