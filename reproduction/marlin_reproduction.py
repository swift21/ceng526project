# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python (marlin)
#     language: python
#     name: marlin
# ---

# %% [markdown]
# # Reproducing MARLIN on an NVIDIA RTX 3060 Laptop GPU
#
# **Paper:** E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh —
# *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*, arXiv:2408.11743 (PPoPP'25).
# **Code:** the authors' repository <https://github.com/IST-DASLab/marlin> (commit `1f25790`), used unmodified in `../marlin`.
#
# MARLIN is an FP16×INT4 matmul kernel (activations FP16, weights 4-bit, group size 128). The claim is that,
# because modern GPUs have FLOP:byte ratios of ~100–200, a well-engineered kernel can stay *memory-bound* and
# keep the near-ideal ≈3.87× speedup from 4× less weight traffic not only at batch 1, but up to batch 16–32.
#
# | Paper experiment | What we run here | Section |
# |---|---|---|
# | Correctness (authors' `test.py`) | unchanged + extra real-shape check | 2 |
# | Fig. 1 — peak speedup vs batch, 72k×18k matrix (A10) | same matrix **and** the SM-scaled "ideal" shape of `bench.py` | 3 |
# | Fig. 9 — Llama/Falcon layer shapes at batch 16 (A10/3090/A6000/A100) | same shapes, + full batch sweep | 4 |
# | authors' `bench.py` raw output | unchanged except the SM-count lookup | 5 |
# | Fig. 10 — sustained performance (locked base clock) | sustained / throttled run (+ locked clock if root) | 6 |
# | Fig. 11 — roofline, square matrices 2^12–2^15 | same shapes, batch 1 … 16384 | 7 |
# | README table / Table 1 — GPTQ accuracy (Llama-2) | authors' GPTQ script on TinyLlama-1.1B (Llama-2 arch.) | 8 |
# | Fig. 14 / Table 2 — end-to-end vLLM decode speedup | CUDA-graph decode loop, FP16 vs Marlin, TinyLlama-1.1B | 9 |
#
# Run the whole notebook top-to-bottom (≈25 min). Results are written to `results/*.csv` and figures to `figures/`.

# %% [markdown]
# ## 0. Setup and environment

# %%
import json, os, platform, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

HERE = Path(os.environ.get('REPRO_DIR', Path.cwd()))   # folder with repro_utils.py / kernel_fix/
REPO = (HERE / '..' / 'marlin').resolve()          # authors' repository
OUT = Path(os.environ.get('OUT_DIR', HERE))       # local: this folder; Modal: results/<gpu>/
RES, FIG = OUT / 'results', OUT / 'figures'
(RES / 'logs').mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

import marlin
import repro_utils as U

torch.backends.cuda.matmul.allow_tf32 = False
PY = sys.executable
RUN_ACC = os.environ.get('RUN_ACCURACY', '1') == '1'   # sections 8 (accuracy) and 9 (end-to-end) need a GPTQ checkpoint
RUN_E2E = os.environ.get('RUN_E2E', '1') == '1'
SEQLEN = int(os.environ.get('SEQLEN', 2048))
MODEL = os.environ.get('MODEL') or next((Path.home() / '.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-intermediate-step-1431k-3T/snapshots').glob('*'), Path('')).as_posix()
CKPT = Path(os.environ.get('CKPT', HERE / 'checkpoints' / 'tinyllama.marlin.g128'))
GPTQ_LOGS = Path(os.environ.get('GPTQ_LOGS', RES / 'logs'))   # where run_gptq.py logs live
C4_FILE = os.environ.get('C4_FILE', str(HERE / '..' / 'data' / 'c4-validation.00000-of-00008.json.gz'))
MODEL_NAME = os.environ.get('MODEL_NAME', 'TinyLlama-1.1B')
GPU_LABEL = torch.cuda.get_device_name(0).replace('NVIDIA ', '').replace('GeForce ', '').replace(' GPU', '')

# Plot style: one categorical order everywhere (blue = this reproduction, orange = paper A10, aqua = paper 3090, ...)
C = {'ours': '#257de0', 'A10': '#f47230', '3090': '#00b894', 'A6000': '#f2a600', 'A100': '#ee7fac',
     'ideal': '#666666', 'fp16': '#6a4ce2'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e5e5e5', 'axes.edgecolor': '#666666',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'lines.linewidth': 2, 'lines.markersize': 7, 'font.size': 11})

def sh(cmd, cwd=None):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd).stdout.strip()

props = torch.cuda.get_device_properties(0)
SMS = props.multi_processor_count
env = {
    'gpu': props.name, 'compute_capability': f'{props.major}.{props.minor}', 'sms': SMS,
    'gpu_mem_gib': round(props.total_memory / 2**30, 2),
    'l2_cache_mib': round(getattr(props, 'L2_cache_size', 0) / 2**20, 2),
    'max_sm_clock_mhz': sh('nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits'),
    'max_mem_clock_mhz': sh('nvidia-smi --query-gpu=clocks.max.memory --format=csv,noheader,nounits'),
    'power_limit_w': sh('nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits'),
    'driver': sh('nvidia-smi --query-gpu=driver_version --format=csv,noheader'),
    'cpu': sh("lscpu | grep 'Model name' | sed 's/.*: *//'"),
    'os': platform.platform(),
    'python': platform.python_version(), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
    'nvcc': sh("nvcc --version | grep release | sed 's/.*release //'"),
    'gcc': sh('gcc -dumpfullversion'),
    'transformers': __import__('transformers').__version__, 'datasets': __import__('datasets').__version__,
    'marlin_commit': sh('git rev-parse --short HEAD', cwd=REPO) or os.environ.get('MARLIN_COMMIT', ''),
    'marlin_pkg': marlin.__file__,
}
json.dump(env, open(RES / 'environment.json', 'w'), indent=1)
pd.Series(env).to_frame('value')

# %% [markdown]
# ## 1. Hardware roofs of *this* GPU (needed to interpret everything else)
#
# MARLIN's argument is a roofline argument: an FP16×INT4 matmul with batch $M$ performs $2MKN$ FLOPs and must
# read $KN/2$ bytes of weights. It stays memory-bound while
# $\frac{2MKN}{P} < \frac{KN/2}{BW} \iff M < \frac{P}{4\,BW}$.
# We measure the peak FP16 tensor-core throughput $P$ (FP32 accumulation, as used by both cuBLAS and Marlin) and the
# DRAM bandwidth $BW$.

# %%
def measure_roofs():
    out = {}
    a = torch.randn(8192, 8192, dtype=torch.half, device=U.DEV); b = torch.randn_like(a); c = torch.empty_like(a)
    t = U.cuda_time(lambda: torch.matmul(a, b, out=c), target_s=1.0)
    out['P_tflops'] = 2 * 8192**3 / t / 1e12
    del a, b, c
    x = torch.empty(1024 * 2**20, dtype=torch.uint8, device=U.DEV); y = torch.empty_like(x)
    t = U.cuda_time(lambda: y.copy_(x), target_s=1.0)
    out['BW_copy_gbs'] = 2 * x.numel() / t / 1e9
    del x, y
    # bandwidth actually reached by an FP16 GEMV on a large matrix (an upper bound that a GEMV-style kernel can hit)
    torch.cuda.empty_cache()
    A = torch.randn(1, 73728, dtype=torch.half, device=U.DEV)
    B_ref = torch.randn(73728, 18432, dtype=torch.half, device=U.DEV); Cc = torch.empty(1, 18432, dtype=torch.half, device=U.DEV)
    t = U.cuda_time(lambda: torch.matmul(A, B_ref, out=Cc), target_s=1.0)
    out['BW_gemv_gbs'] = U.bytes_fp16(1, 18432, 73728) / t / 1e9
    del A, B_ref, Cc; torch.cuda.empty_cache()
    return out

roofs = measure_roofs()
P = roofs['P_tflops'] * 1e12
BW = max(roofs['BW_copy_gbs'], roofs['BW_gemv_gbs']) * 1e9
roofs.update({'BW_used_gbs': BW / 1e9, 'flop_per_byte': P / BW, 'M_crossover_int4': P / (4 * BW),
              'M_crossover_fp16': P / BW})
# A10 for comparison (spec sheet: 125 TFLOP/s dense FP16 tensor, 600 GB/s; the paper quotes FLOP:byte ~200)
a10 = {'P_tflops': 125, 'BW_used_gbs': 600, 'flop_per_byte': 125e12 / 600e9, 'M_crossover_int4': 125e12 / 600e9 / 4}
json.dump(roofs, open(RES / 'roofs.json', 'w'), indent=1)
pd.DataFrame({f'{GPU_LABEL} (measured)': roofs, 'A10 (spec, paper GPU)': a10}).round(2)

# %% [markdown]
# **Reading:** this GPU's FLOP:byte ratio is ~2.5× lower than the A10's, mostly because consumer (GeForce) Ampere
# runs FP16 tensor-core math with FP32 accumulation at half rate. MARLIN should therefore be near-ideal only up to
# batch ≈ $P/(4BW)$ ≈ 20 here (≈ 50 on the A10). This is the main lens for all differences below.

# %% [markdown]
# ## 2. Correctness
# ### 2a. The authors' unit tests (`test.py`, unchanged)

# %%
r = subprocess.run([PY, 'test.py'], cwd=REPO, capture_output=True, text=True)
summary = [l for l in r.stderr.splitlines() if l.startswith(('Ran', 'OK', 'FAIL', 'ERROR'))]
print('\n'.join(summary))
open(RES / 'logs' / 'test_py.log', 'w').write(r.stdout + r.stderr)
assert 'OK' in summary[-1]

# %% [markdown]
# ### 2b. Extra check: real quantized weights on Llama-7B layer shapes
# The authors' `test_llama_shapes` is disabled (`return` at its start). We quantize random weights with group size
# 128, pack them with `marlin.Layer.pack`, and compare Marlin's output against FP16 `matmul` with the dequantized
# weights. The tolerance is the same as in `test.py` (mean relative error < 1e-3). We run the authors' kernel
# (`original`) and our patched kernel (`fixed`, see 2c).

# %%
FIX = U.load_fixed_kernel()
rows = []
torch.manual_seed(0)
for (k, n) in [(4096, 3 * 4096), (4096, 4096), (4096, 2 * 10752), (10752, 4096)]:
    w = torch.randn(k, n, dtype=torch.half, device=U.DEV)
    ref, sc = U.quantize_rtn(w, 128)
    layer = U.make_marlin_layer(ref, sc, 128)
    for m in [1, 16, 64, 128]:
        A = torch.randn(m, k, dtype=torch.half, device=U.DEV)
        exp = A @ ref
        for kern in ['original', FIX]:
            with U.use_kernel(kern):
                out = layer(A)
            rows.append({'kernel': 'original' if kern == 'original' else 'fixed', 'k': k, 'n': n, 'm': m,
                         'rel_err': ((out - exp).abs().mean() / exp.abs().mean()).item()})
    del w, ref, sc, layer; torch.cuda.empty_cache()
corr = pd.DataFrame(rows)
corr.to_csv(RES / 'correctness_llama7b_shapes.csv', index=False)
assert (corr[corr.kernel == 'fixed'].rel_err < 1e-3).all()
print('original kernel fails the 1e-3 tolerance in', int((corr[corr.kernel == 'original'].rel_err >= 1e-3).sum()), 'of 16 cases')
corr.pivot(index=['kernel', 'k', 'n'], columns='m', values='rel_err').map(lambda v: f'{v:.1e}')

# %% [markdown]
# ### 2c. A race condition in the authors' kernel (groupsize 128, batch > 16)
#
# **Finding.** With group size 128 and batch > 16, the published kernel returns *wrong and non-deterministic*
# results on this GPU (relative error 2–8 % instead of ~4e-4, changing between identical calls). Per-channel
# quantization (groupsize −1) and batch ≤ 16 are always correct. The same symptom was reported upstream on a Jetson
# Orin (sm_87) in IST-DASLab/marlin#45 (open, no fix); `test.py` misses it because its Llama-shape test is disabled
# and its grouped test only uses batch 16.
#
# **Cause.** For batch > 16 the kernel uses `thread_k = 64`, so one 128-group spans *two* pipeline stages, and the
# original code stores that group's scales only in the first of the two stages' shared-memory slots. While warps
# compute the second stage, the pipeline already prefetches (via `cp.async`) the *next* group's scales into that same
# slot. Nothing orders this write after slower warps' reads of the old scales (a write-after-read race on shared
# memory). For batch ≤ 16 `thread_k = 128` gives one group per stage, so the slot is never shared.
#
# **Fix (C).** Fetch the scales into every stage's own slot (2 KB of extra shared memory traffic per 4 tiles) and read
# them from the stage being computed — the same protection the A/B tiles already have (`kernel_fix/fixC.diff`, 2 hunks).
# Two "extra `__syncthreads()`" hypotheses (A: before re-starting the pipeline at a slice change; B: the barrier
# suggested in IST-DASLab/marlin#42) do **not** fix it. Compute Sanitizer's racecheck reports 0 hazards (it does not
# see this `cp.async`-vs-`ld.shared` race), so it was found by targeted tests and code reading.

# %%
r = subprocess.run([PY, str(HERE / 'kernel_fix' / 'check_fix.py')], capture_output=True, text=True,
                   env=dict(os.environ, OUT_DIR=str(OUT)))
open(RES / 'logs' / 'kernel_fix.log', 'w').write(r.stdout + r.stderr)
print(r.stdout[-3000:])
fix_sum = pd.read_csv(RES / 'kernel_fix_summary.csv', index_col=0)
fix_sum

# %% [markdown]
# ## 3. Peak performance vs. batch size (paper Fig. 1)
#
# Paper setting: one 72k×18k (K×N = 73728×18432) FP16×INT4 matmul with group size 128 on an A10; speedup is
# relative to FP16 `torch.matmul` (cuBLAS). The authors' `bench.py` builds this "ideal" matrix as
# $K = 4\cdot256\cdot\#SMs$, $N = 256\cdot\#SMs$ (for the A10's 72 SMs = 72k×18k), i.e. a shape that partitions
# perfectly over the SMs. We run **both**: the paper's exact matrix and the shape that is "ideal" for the SM count of the GPU we run on.
#
# The **ideal** curve is $t_{FP16}^{measured} / \max(\text{bytes}_{INT4}/BW,\ 2MKN/P)$, i.e. the speedup of a
# perfect kernel bound by our measured roofs. At small batch it reduces to the 3.87× weight-traffic ratio quoted in the paper
# (16 bits vs 4 + 16/128 = 4.125 bits).

# %%
PAPER_FIG1_A10 = {  # read off the paper's Fig. 1 / README peak.png (±0.03)
    'marlin': {1: 3.87, 2: 3.87, 4: 3.87, 8: 3.89, 16: 3.89, 32: 3.82, 64: 3.09, 128: 1.55},
    'ideal':  {1: 3.87, 2: 3.87, 4: 3.87, 8: 3.87, 16: 3.86, 32: 3.85, 64: 3.27, 128: 1.65},
}
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]

def peak_sweep(k, n, label, sms=SMS):
    rows = []
    for m in BATCHES:
        # bench.py uses a special thread shape for the ideal matrix at batch 16; we do the same, and keep the
        # faster of default/special so that both shapes are treated identically
        t_d, t_q, t_f = U.bench_pair(m, n, k, 128, -1, -1, sms, fixed=True)
        if m == 16:
            _, t_q2, t_f2 = U.bench_pair(m, n, k, 128, 64, 256, sms, dense=False, fixed=True)
            t_q, t_f = min(t_q, t_q2), min(t_f, t_f2)
        ideal_q = max(U.bytes_int4(m, n, k) / BW, 2 * m * k * n / P)
        rows.append({'shape': label, 'k': k, 'n': n, 'batch': m, 't_fp16_ms': t_d * 1e3, 't_marlin_ms': t_q * 1e3,
                     'speedup': t_d / t_q, 'ideal': t_d / ideal_q,
                     't_fixed_ms': t_f * 1e3, 'speedup_fixed': t_d / t_f, 'fix_overhead_%': (t_f / t_q - 1) * 100,
                     'marlin_tflops': 2 * m * k * n / t_q / 1e12,
                     'marlin_gbs': U.bytes_int4(m, n, k) / t_q / 1e9,
                     'fp16_gbs': U.bytes_fp16(m, n, k) / t_d / 1e9, **U.gpu_state()})
        time.sleep(0.5)   # brief cool-down like bench.py
    return rows

peak = pd.DataFrame(peak_sweep(73728, 18432, 'paper 72k×18k') +
                    peak_sweep(4 * 256 * SMS, 256 * SMS, f'SM-ideal {4*256*SMS//1024}k×{256*SMS//1024}k'))
peak.to_csv(RES / 'fig1_peak.csv', index=False)
peak[['shape', 'batch', 't_fp16_ms', 't_marlin_ms', 'speedup', 'speedup_fixed', 'fix_overhead_%', 'ideal', 'marlin_tflops', 'marlin_gbs', 'sm_clock_mhz']].round(2)

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(BATCHES))
for (label, g), mk in zip(peak.groupby('shape', sort=False), ['o', 's']):
    ax.plot(x, g.speedup, marker=mk, color=C['ours'], ls='-' if mk == 'o' else ':', label=f'Marlin, {GPU_LABEL} ({label})')
g = peak[peak['shape'] == 'paper 72k×18k']
ax.plot(x, g.ideal, color=C['ideal'], ls='--', marker='.', label=f'ideal, {GPU_LABEL} (roofline)')
ax.plot(x, [PAPER_FIG1_A10['marlin'][b] for b in BATCHES], marker='^', color=C['A10'], label='Marlin, A10 (paper)')
ax.plot(x, [PAPER_FIG1_A10['ideal'][b] for b in BATCHES], color=C['A10'], ls='--', lw=1, label='ideal, A10 (paper)')
ax.set_xticks(x, BATCHES); ax.set_xlabel('batch size (tokens)'); ax.set_ylabel('speedup over FP16 cuBLAS')
ax.set_ylim(0, 4.5); ax.set_title('FP16×INT4 (g=128) matmul: speedup vs batch size', loc='left')
ax.legend(frameon=False, fontsize=9, loc='lower left')
fig.tight_layout(); fig.savefig(FIG / 'fig1_peak.png', dpi=200); plt.show()

# %% [markdown]
# ## 4. Real layer shapes (paper Fig. 9)
# Overall speedup across all linear layers of a Transformer block (fused QKV, O, fused gate+up, down), exactly the
# shape list of `bench.py`, at batch 16 as in the paper, plus the full batch sweep.

# %%
MODELS = {  # (K, N) per layer, copied from the authors' bench.py
    'Llama7B': [(4096, 3 * 4096), (4096, 4096), (4096, 2 * 10752), (10752, 4096)],
    'Llama13B': [(5120, 3 * 5120), (5120, 5120), (5120, 2 * 13568), (13568, 5120)],
    'Llama33B': [(6656, 3 * 6656), (6656, 6656), (6656, 2 * 17664), (17664, 6656)],
    'Llama65B': [(8192, 3 * 8192), (8192, 8192), (8192, 2 * 21760), (21760, 8192)],
    'Falcon180B': [(14848, 14848 * 5 + 1024), (14848 * 5, 14848)],
}
PAPER_FIG9 = {  # batch 16, read off the paper's Fig. 9 / README models.png (±0.03)
    'A10':   {'Llama7B': 3.69, 'Llama13B': 3.79, 'Llama33B': 3.83, 'Llama65B': 3.85, 'Falcon180B': 3.74},
    '3090':  {'Llama7B': 3.60, 'Llama13B': 3.69, 'Llama33B': 4.14, 'Llama65B': 4.05, 'Falcon180B': 4.26},
    'A6000': {'Llama7B': 3.40, 'Llama13B': 3.65, 'Llama33B': 3.78, 'Llama65B': 3.87, 'Falcon180B': 3.81},
    'A100':  {'Llama7B': 2.22, 'Llama13B': 2.80, 'Llama33B': 3.04, 'Llama65B': 3.20, 'Falcon180B': 3.64},
}
rows = []
for model, layers in MODELS.items():
    for m in BATCHES:
        td = tq = 0.0
        for (k, n) in layers:
            t_d, t_q = U.bench_pair(m, n, k, 128, -1, -1, SMS)
            td += t_d; tq += t_q
        rows.append({'model': model, 'batch': m, 't_fp16_ms': td * 1e3, 't_marlin_ms': tq * 1e3, 'speedup': td / tq,
                     **U.gpu_state()})
models = pd.DataFrame(rows)
models.to_csv(RES / 'fig9_models.csv', index=False)
models.pivot(index='model', columns='batch', values='speedup').loc[list(MODELS)].round(2)

# %%
b16 = models[models.batch == 16].set_index('model').speedup.loc[list(MODELS)]
tab9 = pd.DataFrame({f'{GPU_LABEL} (ours)': b16, **{f'{g} (paper)': pd.Series(v) for g, v in PAPER_FIG9.items()}}).round(2)
tab9.to_csv(RES / 'fig9_table.csv'); display(tab9)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axs[0]; w = 0.16; xs = np.arange(len(MODELS))
series = [(f'{GPU_LABEL} (ours)', C['ours'])] + [(f'{g} (paper)', C[g]) for g in PAPER_FIG9]
for i, (col, colr) in enumerate(series):
    ax.bar(xs + (i - 2) * w, tab9[col], w - 0.02, color=colr, label=col)
ax.set_xticks(xs, list(MODELS)); ax.set_ylabel('speedup over FP16 (batch 16)'); ax.set_ylim(0, 4.6)
ax.set_title('All linear layers of one block, batch 16', loc='left'); ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left')
ax = axs[1]
for i, model in enumerate(MODELS):
    g = models[models.model == model]
    ax.plot(np.arange(len(BATCHES)), g.speedup, marker='o', color=list(C.values())[i] if i else C['ours'], label=model)
ax.set_xticks(np.arange(len(BATCHES)), BATCHES); ax.set_xlabel('batch size'); ax.set_ylabel('speedup over FP16')
ax.set_ylim(0, 4.6); ax.set_title(f'Same layer sets, batch sweep ({GPU_LABEL})', loc='left'); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / 'fig9_models.png', dpi=200); plt.show()

# %% [markdown]
# ## 5. The authors' `bench.py`, as published
# `bench.py` only knows the SM counts of A100/A10/3090/A6000 and otherwise sets `SMS = -1`, which makes its "ideal"
# shape negative. The *only* change we make is to query the SM count for unknown GPUs. Its timing method is the
# authors' (wall clock over 10 iterations, 1 s cool-down), so these numbers are noisier than our CUDA-event ones.

# %%
src = open(REPO / 'bench.py').read()
old = "else:\n    SMS = -1"
assert src.count(old) == 1
patched = src.replace(old, "else:\n    SMS = torch.cuda.get_device_properties(0).multi_processor_count")
open(RES / 'logs' / 'bench_patched.py', 'w').write(patched)
r = subprocess.run([PY, str(RES / 'logs' / 'bench_patched.py')], cwd=REPO, capture_output=True, text=True)
open(RES / 'logs' / 'bench_py.log', 'w').write(r.stdout + r.stderr)
print(r.stdout)

# %% [markdown]
# ## 6. Sustained performance (paper Fig. 10)
#
# The paper locks the A10 at its base clock (`nvidia-smi --lock-gpu-clocks`) and finds that prior kernels lose
# relative speedup, but Marlin stays at the (lower-clock) ideal. Locking clocks needs root. This cell does:
#
# * if the environment variable `MARLIN_LOCKED_CLOCK` is set (you ran e.g. `sudo nvidia-smi -lgc 1200,1200` before
#   starting Jupyter), the peak sweep is repeated at that locked clock;
# * otherwise a **sustained** run: the GPU is heat-soaked for 60 s and the sweep is then run back-to-back with no
#   cool-down, which on a laptop is the realistic "sustained" state (power/thermal throttling).
#
# In both cases P is re-measured in that state, so the ideal curve uses the reduced compute roof.

# %%
locked = os.environ.get('MARLIN_LOCKED_CLOCK')
mode = f'locked SM clock {locked} MHz' if locked else 'sustained (heat-soaked, no cool-down)'
if not locked:
    A, B, Cc, B_ref, s, ws = U.get_problem(64, 18432, 36864)   # half the 72k matrix: FP16+INT4 copies fit in 6 GB
    t_end = time.time() + 60
    while time.time() < t_end:
        for _ in range(20):
            torch.matmul(A, B_ref, out=Cc); marlin.mul(A, B, Cc, s, ws, -1, -1, SMS)
        torch.cuda.synchronize()
    del A, B, Cc, B_ref, s, ws; torch.cuda.empty_cache()
roofs_s = measure_roofs()
P_boost = P
P = roofs_s['P_tflops'] * 1e12      # ideal curve below uses the sustained compute roof
_sleep = time.sleep; time.sleep = lambda s: None   # no cool-down between measurements
try:
    sus = pd.DataFrame(peak_sweep(73728, 18432, 'paper 72k×18k'))
finally:
    time.sleep = _sleep; P = P_boost
sus['mode'] = mode
sus.to_csv(RES / 'fig10_sustained.csv', index=False)
print(mode, '| sustained roofs:', {k: round(v, 1) for k, v in roofs_s.items()})
cmp = pd.DataFrame({'boost: speedup': peak[peak['shape'] == 'paper 72k×18k'].set_index('batch').speedup,
                    'boost: SM MHz': peak[peak['shape'] == 'paper 72k×18k'].set_index('batch').sm_clock_mhz,
                    'sustained: speedup': sus.set_index('batch').speedup,
                    'sustained: ideal': sus.set_index('batch').ideal,
                    'sustained: SM MHz': sus.set_index('batch').sm_clock_mhz,
                    'sustained: temp C': sus.set_index('batch').temp_c})
cmp.round(2)

# %%
PAPER_FIG10_A10 = {'marlin': {1: 3.86, 2: 3.88, 4: 3.89, 8: 3.91, 16: 3.93, 32: 3.27, 64: 1.71, 128: 1.00},
                   'ideal':  {1: 3.87, 2: 3.87, 4: 3.87, 8: 3.87, 16: 3.87, 32: 3.41, 64: 1.71, 128: 1.00}}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(x, cmp['boost: speedup'], marker='o', color=C['ours'], ls=':', lw=1.5, label=f'Marlin, {GPU_LABEL}, boost')
ax.plot(x, cmp['sustained: speedup'], marker='o', color=C['ours'], label=f'Marlin, {GPU_LABEL}, {mode}')
ax.plot(x, cmp['sustained: ideal'], color=C['ideal'], ls='--', marker='.', label=f'ideal, {GPU_LABEL}, same state')
ax.plot(x, [PAPER_FIG10_A10['marlin'][b] for b in BATCHES], marker='^', color=C['A10'], label='Marlin, A10 base clock (paper)')
ax.set_xticks(x, BATCHES); ax.set_xlabel('batch size'); ax.set_ylabel('speedup over FP16'); ax.set_ylim(0, 4.5)
ax.set_title('Sustained performance, 72k×18k', loc='left'); ax.legend(frameon=False, fontsize=9, loc='lower left')
fig.tight_layout(); fig.savefig(FIG / 'fig10_sustained.png', dpi=200); plt.show()

# %% [markdown]
# ## 7. Roofline (paper Fig. 11) and the large-batch "prefill" claim
# Square weight matrices $2^{12}$ … $2^{15}$, batch $2^0$ … $2^{14}$ (the paper goes to $2^{16}$; we stop where the
# 6 GB card runs out of memory). Arithmetic intensity is FLOPs / bytes moved by the INT4 kernel. We also time
# FP16 cuBLAS on the same problems to check the paper's claim that Marlin is "nearly identical to an uncompressed
# compute-bound matmul up to batch 1024, with ≈10% slow-down at larger shapes" (stated for the A100).

# %%
rows = []
free_budget = 0.75 * torch.cuda.mem_get_info()[0]   # 4.3 GB on the 6 GB laptop card
for e in [12, 13, 14, 15]:
    kn = 2 ** e
    for p in range(0, 15):
        m = 2 ** p
        need = 2 * kn * kn + 4 * m * kn        # FP16 weights + A + C (INT4 copy is allocated after FP16 is freed)
        if need > free_budget:
            break
        t_d, t_q = U.bench_pair(m, kn, kn, 128, -1, -1, SMS)
        fl = 2 * m * kn * kn
        rows.append({'kn': kn, 'batch': m, 'ai_int4': fl / U.bytes_int4(m, kn, kn), 'marlin_tflops': fl / t_q / 1e12,
                     'fp16_tflops': fl / t_d / 1e12, 'marlin_over_fp16': t_d / t_q, **U.gpu_state()})
roof = pd.DataFrame(rows)
roof.to_csv(RES / 'fig11_roofline.csv', index=False)
roof.pivot(index='batch', columns='kn', values='marlin_over_fp16').round(2)

# %%
fig, ax = plt.subplots(figsize=(8, 4.6))
ai = np.logspace(0, 4.2, 200)
ax.plot(ai, np.minimum(P, ai * BW) / 1e12, color=C['ideal'], lw=1.5, ls='--', label=f'roof: {P/1e12:.0f} TFLOP/s, {BW/1e9:.0f} GB/s')
for i, (kn, g) in enumerate(roof.groupby('kn')):
    ax.plot(g.ai_int4, g.marlin_tflops, marker='o', ms=5, color=[C['ours'], C['A10'], C['3090'], C['A6000']][i], label=f'{kn}×{kn}')
ax.axvline(P / BW, color='#bbbbbb', lw=1)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('arithmetic intensity of the INT4 problem (FLOP/byte)')
ax.set_ylabel('Marlin TFLOP/s'); ax.set_title(f'Marlin roofline on {GPU_LABEL} (batch 1 … 16384)', loc='left')
ax.legend(frameon=False, fontsize=9, loc='lower right')
fig.tight_layout(); fig.savefig(FIG / 'fig11_roofline.png', dpi=200); plt.show()

# %% [markdown]
# ## 8. Accuracy with the authors' GPTQ variant (README table / paper Table 1)
#
# The paper quantizes Llama-2-7B/13B/70B. Llama-2-7B in FP16 is 13.5 GB and does not fit this machine's 6 GB GPU
# (nor, comfortably, its 15 GB RAM / free disk), so we run the **unchanged** authors' pipeline on
# **TinyLlama-1.1B** (3T-token checkpoint), which has exactly the Llama-2 architecture and tokenizer (22 layers,
# hidden 2048, GQA with 4 KV heads; every linear layer satisfies Marlin's K%128 / N%256 constraints).
# `run_gptq.py` applies three asserted patches (seqlen 4096→2048; dtype fp32→fp16; RedPajama sample, now behind an
# HF login → C4 validation shard as calibration/second eval set). Commands (run before this notebook, ~10 min):
#
# ```
# SEQLEN=2048 python run_gptq.py $MODEL --wbits 16                              # FP16 baseline
# SEQLEN=2048 python run_gptq.py $MODEL --wbits 4 --save checkpoints/tinyllama  # GPTQ + export Marlin checkpoint
# SEQLEN=2048 python run_gptq.py $MODEL --wbits 4 --nearest                     # RTN baseline
# ```
# We then **load the exported Marlin checkpoint** (same code as the authors' `eval.py`) and evaluate perplexity
# with the real Marlin kernels in every linear layer — the end-to-end correctness check of the kernel.

# %%
if RUN_ACC:
    def parse_ppl(log):
        txt = open(GPTQ_LOGS / log).read().splitlines()
        out = {}
        for i, l in enumerate(txt):
            if l.strip() in ('wikitext2', 'red'):
                vals = [float(x) for x in txt[i + 1:] if re.fullmatch(r'\d+\.\d+', x.strip())]
                out['WikiText2' if l.strip() == 'wikitext2' else 'C4'] = vals[0]
        return out

    acc = pd.DataFrame({'FP16': parse_ppl('gptq_fp16.log'), 'RTN INT4 g128': parse_ppl('rtn_int4.log'),
                        'GPTQ INT4 g128 (fake-quant)': parse_ppl('gptq_int4.log')}).T

    # --- real Marlin kernels end-to-end ---
    sys.path.insert(0, str(REPO / 'gptq'))
    import datasets as _ds
    _orig_load = _ds.load_dataset
    _ds.load_dataset = lambda name, *a, **k: (_orig_load('json', data_files=C4_FILE, split='train')
                                              if name == 'togethercomputer/RedPajama-Data-1T-Sample' else _orig_load(name, *a, **k))
    import datautils
    _, wiki_test = datautils.get_loaders('wikitext2', seed=0, model=MODEL, seqlen=SEQLEN)
    _, c4_test = datautils.get_loaders('red', nsamples=0, seed=0, model=MODEL, seqlen=SEQLEN)

    ckpt = CKPT
    mq = U.load_marlin_llama(MODEL, ckpt).to(U.DEV)
    n_marlin = sum(isinstance(mod, marlin.Layer) for mod in mq.modules())
    for label, kern in [('GPTQ INT4 g128 (Marlin kernel, original)', 'original'), ('GPTQ INT4 g128 (Marlin kernel, fixed)', FIX)]:
        with U.use_kernel(kern):
            acc.loc[label] = {'WikiText2': U.perplexity(mq, wiki_test, SEQLEN), 'C4': U.perplexity(mq, c4_test, SEQLEN)}
    print(f'{n_marlin} linear layers run through marlin.mul; checkpoint size {ckpt.stat().st_size/2**20:.0f} MiB')
    del mq; torch.cuda.empty_cache()

    PAPER_ACC = pd.DataFrame({'WikiText2': {'FP16': 5.12, 'GPTQ INT4 g128': 5.27}, 'RedPajama': {'FP16': 6.14, 'GPTQ INT4 g128': 6.30}})
    acc['ΔWiki2 vs FP16'] = acc.WikiText2 - acc.loc['FP16', 'WikiText2']
    acc['ΔC4 vs FP16'] = acc.C4 - acc.loc['FP16', 'C4']
    acc.to_csv(RES / 'accuracy.csv')
    display(acc.round(3))
    print('Paper (Llama-2-7B, authors README):'); display(PAPER_ACC)
else:
    print('skipped on this run (RUN_ACCURACY/RUN_E2E=0)')

# %% [markdown]
# ## 9. End-to-end decode speedup (paper Fig. 14 / Table 2)
#
# The paper integrates Marlin into vLLM and measures the time to generate tokens 2–64 after a 64-token prompt
# (Llama-2-7B, A10/3090/...). vLLM would not fit next to the FP16 Llama-2-7B baseline in 6 GB, so we reproduce the
# *mechanism* with the model we have: TinyLlama-1.1B, FP16 vs. the GPTQ/Marlin checkpoint from Section 8, using a
# small decoder (`repro_utils.GraphDecoder`) that — like vLLM's decode path — runs each step as a single
# **CUDA graph** with a static KV cache. FP16 and Marlin share the exact same code; only the 154 linear layers
# differ (`nn.Linear`→cuBLAS vs `marlin.Layer`). The LM head stays FP16 in both, as in vLLM.
#
# First we validate the decoder against HuggingFace's forward pass.

# %%
if RUN_ACC and RUN_E2E:
    torch.manual_seed(0)
    PROMPT, GEN = 64, 63
    m16 = U.load_fp16_llama(MODEL).to(U.DEV)
    prompt = torch.randint(100, 30000, (4, PROMPT), device=U.DEV)
    with torch.no_grad():
        hf_next = m16(prompt).logits[:, -1].argmax(-1)
    d = U.GraphDecoder(m16, 4, PROMPT + GEN + 1); d.capture(); d.prefill(prompt)
    print('decoder vs HF: first generated token identical for all 4 sequences:', bool((d.tok[:, 0] == hf_next).all()))
    assert (d.tok[:, 0] == hf_next).all()
    del d

    def e2e(model, name, batches=BATCHES, reps=3):
        rows = []
        for b in batches:
            dec = U.GraphDecoder(model, b, PROMPT + GEN + 1); dec.capture()
            pr = torch.randint(100, 30000, (b, PROMPT), device=U.DEV)
            ts = []
            for _ in range(reps):
                dec.prefill(pr)
                t, toks = dec.time_generation(GEN)
                ts.append(t)
            rows.append({'model': name, 'batch': b, 'gen_time_s': float(np.median(ts)), 'ms_per_token': np.median(ts) / GEN * 1e3,
                         'tokens_per_s': b * GEN / np.median(ts), **U.gpu_state()})
            del dec; torch.cuda.empty_cache()
        return rows, toks

    rows_fp16, toks16 = e2e(m16, 'FP16')
    # eager (no CUDA graph) decode at batch 1, to show why graphs matter for small models
    dec = U.GraphDecoder(m16, 1, PROMPT + GEN + 1)
    with torch.no_grad():
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for i in range(GEN):
            dec.pos.fill_(i); dec.step()
        torch.cuda.synchronize(); eager_fp16 = (time.perf_counter() - t0) / GEN * 1e3
    del dec, m16; torch.cuda.empty_cache()

    mq = U.load_marlin_llama(MODEL, ckpt).to(U.DEV)
    rows_q, toksq = e2e(mq, 'Marlin INT4')                    # authors' kernel
    with U.use_kernel(FIX):
        rows_qf, toksqf = e2e(mq, 'Marlin INT4 (fixed)')      # patched kernel, same model
    # same seed/prompt at the largest batch -> do both kernels generate the same greedy tokens?
    agree = (toksq == toksqf).float().mean().item()
    dec = U.GraphDecoder(mq, 1, PROMPT + GEN + 1)
    with torch.no_grad():
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for i in range(GEN):
            dec.pos.fill_(i); dec.step()
        torch.cuda.synchronize(); eager_q = (time.perf_counter() - t0) / GEN * 1e3
    del dec, mq; torch.cuda.empty_cache()

    e2e_df = pd.DataFrame(rows_fp16 + rows_q + rows_qf)
    e2e_df.to_csv(RES / 'fig14_e2e.csv', index=False)
    sp = e2e_df.pivot(index='batch', columns='model', values='gen_time_s')
    sp['speedup'] = sp['FP16'] / sp['Marlin INT4']
    sp['speedup (fixed kernel)'] = sp['FP16'] / sp['Marlin INT4 (fixed)']
    PAPER_T2 = {'A10, Llama-2-7B (paper)': [2.93, 3.19, 3.02, 2.90, 2.74, 2.26, 1.78, 1.20],
                '3090, Llama-2-7B (paper)': [2.69, 2.58, 2.52, 2.43, 2.30, 1.84, 1.28, 1.11]}
    for k_, v_ in PAPER_T2.items():
        sp[k_] = v_
    sp.to_csv(RES / 'table2_e2e.csv')
    print(f'eager (no CUDA graph) batch 1: FP16 {eager_fp16:.1f} ms/token, Marlin {eager_q:.1f} ms/token  '
          f'(graph: {sp.loc[1, "FP16"]/GEN*1e3:.1f} / {sp.loc[1, "Marlin INT4"]/GEN*1e3:.1f} ms/token)')
    print(f'batch {BATCHES[-1]}: greedy tokens identical between original and fixed kernel: {agree*100:.1f}%')
    sp.round(3)
else:
    print('skipped on this run (RUN_ACCURACY/RUN_E2E=0)')

# %%
if RUN_ACC and RUN_E2E:
    # theoretical e2e bound: bytes of weights read per decode step (embedding gather is negligible)
    cfgm = __import__('transformers').AutoConfig.from_pretrained(MODEL)
    H, I, L, V = cfgm.hidden_size, cfgm.intermediate_size, cfgm.num_hidden_layers, cfgm.vocab_size
    kvh = H // cfgm.num_attention_heads * cfgm.num_key_value_heads
    lin = L * (H * H + 2 * H * kvh + H * H + 3 * H * I)
    w16, w4 = 2 * lin + 2 * V * H, lin * (0.5 + 2 / 128) + 2 * V * H
    print(f'linear params {lin/1e9:.3f} B; weight bytes/step FP16 {w16/1e9:.2f} GB vs Marlin {w4/1e9:.2f} GB '
          f'→ memory-bound e2e ceiling {w16/w4:.2f}× (LM head stays FP16)')

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axs[0]; xb = np.arange(len(BATCHES))
    ax.bar(xb - 0.2, sp['FP16'], 0.38, color=C['fp16'], label='FP16 (cuBLAS)')
    ax.bar(xb + 0.2, sp['Marlin INT4'], 0.38, color=C['ours'], label='Marlin INT4')
    ax.set_xticks(xb, BATCHES); ax.set_xlabel('batch size'); ax.set_ylabel(f'time to generate {GEN} tokens (s)')
    ax.set_title(f'{MODEL_NAME} decode, {GPU_LABEL}', loc='left'); ax.legend(frameon=False)
    ax = axs[1]
    ax.plot(xb, sp['speedup'], marker='o', color=C['ours'], label=f'{MODEL_NAME}, {GPU_LABEL} (ours)')
    ax.plot(xb, sp['A10, Llama-2-7B (paper)'], marker='^', color=C['A10'], label='Llama-2-7B, A10 (paper)')
    ax.plot(xb, sp['3090, Llama-2-7B (paper)'], marker='s', color=C['3090'], label='Llama-2-7B, 3090 (paper)')
    ax.axhline(w16 / w4, color=C['ideal'], ls='--', lw=1.2, label=f'weight-traffic ceiling, TinyLlama ({w16/w4:.2f}×)')
    ax.set_xticks(xb, BATCHES); ax.set_xlabel('batch size'); ax.set_ylabel('end-to-end speedup over FP16'); ax.set_ylim(0, 4)
    ax.set_title('End-to-end decode speedup', loc='left'); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / 'fig14_e2e.png', dpi=200); plt.show()
else:
    print('skipped on this run (RUN_ACCURACY/RUN_E2E=0)')

# %% [markdown]
# ## 10. Summary: our results next to the paper's

# %%
p72 = peak[peak['shape'] == 'paper 72k×18k'].set_index('batch')
OURS = f'ours ({GPU_LABEL})'
rows = [
    *[{'experiment': 'Fig.1 peak 72k×18k', 'setting': f'batch {b}', 'paper (A10)': PAPER_FIG1_A10['marlin'][b],
       OURS: round(p72.speedup[b], 2), 'ours, fixed kernel': round(p72.speedup_fixed[b], 2), 'ideal ours': round(p72.ideal[b], 2)}
      for b in BATCHES],
    *[{'experiment': 'Fig.9 layer shapes, batch 16', 'setting': mdl, 'paper (A10)': PAPER_FIG9['A10'][mdl],
       'paper (3090)': PAPER_FIG9['3090'][mdl], 'paper (A100)': PAPER_FIG9['A100'][mdl], OURS: round(b16[mdl], 2)} for mdl in MODELS],
    *[{'experiment': 'Fig.10 sustained 72k×18k', 'setting': f'batch {b}', 'paper (A10)': PAPER_FIG10_A10['marlin'][b],
       OURS: round(cmp['sustained: speedup'][b], 2), 'ideal ours': round(cmp['sustained: ideal'][b], 2)} for b in BATCHES],
    {'experiment': 'Correctness, Llama-7B shapes, g128 (16 cases)', 'setting': 'cases within 1e-3',
     'paper (A10)': 'not reported', OURS: f"{int((corr[corr.kernel=='original'].rel_err < 1e-3).sum())}/16",
     'ours, fixed kernel': f"{int((corr[corr.kernel=='fixed'].rel_err < 1e-3).sum())}/16"},
]
if RUN_ACC and RUN_E2E:
    rows += [{'experiment': 'Table 2 e2e decode', 'setting': f'batch {b}', 'paper (A10)': sp.loc[b, 'A10, Llama-2-7B (paper)'],
              'paper (3090)': sp.loc[b, '3090, Llama-2-7B (paper)'], OURS: round(sp.loc[b, 'speedup'], 2),
              'ours, fixed kernel': round(sp.loc[b, 'speedup (fixed kernel)'], 2), 'ideal ours': round(w16 / w4, 2)} for b in BATCHES]
if RUN_ACC:
    o, f_ = 'GPTQ INT4 g128 (Marlin kernel, original)', 'GPTQ INT4 g128 (Marlin kernel, fixed)'
    for ds, pap in [('WikiText2', '5.12 → 5.27 (+0.15)'), ('C4', 'RedPajama: 6.14 → 6.30 (+0.16)')]:
        rows.append({'experiment': f'Accuracy {ds} ppl (FP16 → INT4)', 'setting': f'paper: Llama-2-7B; ours: {MODEL_NAME}',
                     'paper (A10)': pap,
                     OURS: f"{acc.loc['FP16', ds]:.2f} → {acc.loc[o, ds]:.2f} (+{acc.loc[o, ds] - acc.loc['FP16', ds]:.2f})",
                     'ours, fixed kernel': f"{acc.loc['FP16', ds]:.2f} → {acc.loc[f_, ds]:.2f} (+{acc.loc[f_, ds] - acc.loc['FP16', ds]:.2f})"})
summary = pd.DataFrame(rows)
summary.to_csv(RES / 'summary.csv', index=False)
open(RES / 'summary.md', 'w').write(summary.fillna('').to_markdown(index=False))
summary.fillna('')
