"""Correctness + speed of the original Marlin kernel vs. patched variants (A, B: one extra __syncthreads(); C: per-stage group scales).

Variants are JIT-compiled from kernel_fix/marlin_kernel_fix*.cu as separate extension modules, so the authors'
installed `marlin_cuda` stays untouched. Usage: python check_fix.py [--quick]
"""
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import marlin
import marlin_cuda
import repro_utils as U

os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f'{torch.cuda.get_device_capability()[0]}.{torch.cuda.get_device_capability()[1]}')
mods = {'original': marlin_cuda}
for v in ['A', 'B', 'C']:
    mods[f'fix{v}'] = load(name=f'marlin_cuda_fix{v}', sources=[str(HERE / 'marlin_cuda.cpp'), str(HERE / f'marlin_kernel_fix{v}.cu')],
                           extra_cuda_cflags=['-O3'], verbose=False)

quick = '--quick' in sys.argv
torch.manual_seed(0)
SHAPES = [(1024, 512), (4096, 4096), (4096, 12288), (4096, 21504), (10752, 4096)]
BATCHES = [16, 32, 48, 64, 128, 1024] if not quick else [16, 64]
REPS = 10 if not quick else 3

rows = []
for (k, n) in SHAPES:
    w = torch.randn(k, n, dtype=torch.half, device=U.DEV)
    ref, sc = U.quantize_rtn(w, 128)
    layer = U.make_marlin_layer(ref, sc, 128)
    for m in BATCHES:
        A = torch.randn(m, k, dtype=torch.half, device=U.DEV)
        exp = A @ ref
        for sms in [-1, 1]:
            for name, mod in mods.items():
                errs, outs = [], []
                for _ in range(REPS):
                    C = torch.empty(m, n, dtype=torch.half, device=U.DEV)
                    ws = torch.zeros(n // 128 * 16, dtype=torch.int32, device=U.DEV)
                    mod.mul(A, layer.B, C, layer.s, ws, -1, -1, sms, 16)
                    torch.cuda.synchronize()
                    errs.append(((C - exp).abs().mean() / exp.abs().mean()).item())
                    outs.append(C)
                deterministic = all(torch.equal(outs[0], o) for o in outs[1:])
                rows.append({'k': k, 'n': n, 'm': m, 'sms': 'all' if sms == -1 else 1, 'kernel': name,
                             'max_rel_err': max(errs), 'pass(<1e-3)': max(errs) < 1e-3, 'deterministic': deterministic})
    del w, ref, sc, layer; torch.cuda.empty_cache()
df = pd.DataFrame(rows)
summary = df.groupby('kernel', sort=False).agg(cases=('pass(<1e-3)', 'size'), passed=('pass(<1e-3)', 'sum'),
                                               deterministic=('deterministic', 'sum'), worst_err=('max_rel_err', 'max'))
print(summary.to_string())

# speed: does the extra barrier cost anything? (Fig. 1 matrix, all SMs)
SMS = torch.cuda.get_device_properties(0).multi_processor_count
k, n = 73728, 18432
torch.cuda.empty_cache()
B = torch.randint(-2**31, 2**31, (k * n // 8,), dtype=torch.int32, device=U.DEV)
s = torch.zeros(k // 128, n, dtype=torch.half, device=U.DEV)
speed = []
for m in ([1, 16, 32, 64, 128] if not quick else [16, 64]):
    A = torch.randn(m, k, dtype=torch.half, device=U.DEV); C = torch.empty(m, n, dtype=torch.half, device=U.DEV)
    ws = torch.zeros(n // 128 * 16, dtype=torch.int32, device=U.DEV)
    row = {'batch': m}
    for name, mod in mods.items():
        row[f'{name}_ms'] = U.cuda_time(lambda: mod.mul(A, B, C, s, ws, -1, -1, SMS, 16)) * 1e3
    speed.append(row)
sp = pd.DataFrame(speed).set_index('batch')
for name in mods:
    if name != 'original':
        sp[f'{name}_slowdown_%'] = (sp[f'{name}_ms'] / sp['original_ms'] - 1) * 100
print(sp.round(3).to_string())

out = Path(os.environ.get('OUT_DIR', HERE.parent)) / 'results'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'kernel_fix_correctness.csv', index=False)
summary.to_csv(out / 'kernel_fix_summary.csv')
sp.to_csv(out / 'kernel_fix_speed.csv')
