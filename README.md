# Reproducing MARLIN (FP16×INT4 LLM inference kernels)

Reproduction of **E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh — *MARLIN: Mixed-Precision
Auto-Regressive Parallel Inference on Large Language Models*, arXiv 2408.11743 (2024)**, using the authors' code
([IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) at `1f25790`,
[IST-DASLab/Sparse-Marlin](https://github.com/IST-DASLab/Sparse-Marlin) at `69c618a`), for the
course **CENG526 High Performance Artificial Intelligence**.

**Summary.**
- **Speed reproduces.** On the paper's own GPU (an NVIDIA A10, rented in the cloud), MARLIN is 3.97–3.99× faster
  than FP16 up to batch 16–32 (paper: 3.87–3.89×), and end-to-end Llama-2-7B decoding is 2.84× faster at batch 1
  (paper: 2.93×). Sparse-MARLIN reaches 5.2×.
- **Accuracy reproduces only with exact arithmetic.** The authors' kernel has a shared-memory race for group size 128
  at batch > 16: it gives wrong and nondeterministic results. This inflates Llama-2-7B WikiText-2 perplexity from
  5.26 to 5.73, and the authors' published (repository README) Llama-2-7B zero-shot MMLU score for the INT4 model (40.07) matches the buggy kernel
  (ours: 40.09), not the correct one (41.41).
- **Our fix** (3 lines) removes the race in both dense and Sparse-MARLIN, at no measurable cost up to batch 32.

---

## 1. Hardware

| | GPU | SMs / memory / L2 | Measured roofs (FP16 matmul, memory) | Used for |
|---|---|---|---|---|
| **Local** (assignment hardware) | NVIDIA GeForce RTX 3060 Laptop GPU (Ampere, sm_86) | 30 SMs, 6 GB, 3 MB L2 | 24.3 TFLOP/s, 311 GB/s (78 FLOP/B) | everything; accuracy/e2e with TinyLlama-1.1B |
| Cloud (Modal "A10G" type) | **NVIDIA A10** (sm_86) — the paper's main GPU | 72 SMs, 24 GB, 6 MB L2 | 76.8 TFLOP/s, 506 GB/s (152 FLOP/B) | kernels, Llama-2-7B accuracy + e2e + MMLU, Sparse-MARLIN |
| Cloud | NVIDIA A100 80GB PCIe (sm_80) — in the paper | 108 SMs, 80 GB, 40 MB L2 | 236 TFLOP/s, 1649 GB/s (143 FLOP/B) | kernels, Llama-2-13B accuracy + MMLU |
| Cloud | NVIDIA L4 (Ada, sm_89) — not in the paper | 58 SMs, 24 GB, 48 MB L2 | 54 TFLOP/s, 262 GB/s (206 FLOP/B) | kernels (high compute-to-bandwidth contrast) |

Local machine: Intel Core i7-10750H, 16 GB RAM, CachyOS Linux (kernel 7.3.8), NVIDIA driver 620.85.02. The final
local run was made from a text console with the desktop stopped (34 MiB of GPU memory in use, laptop on AC power).
Cloud GPUs ran on [Modal](https://modal.com) (driver 620.70.10); total cloud cost ≈ $15.

## 2. Software versions

| | Local | Cloud (Modal image) |
|---|---|---|
| OS | CachyOS, Linux 7.3.8 | Ubuntu 22.04 (`nvidia/cuda:12.8.1-devel`) |
| Python | 3.12.16 (conda env `marlin`) | 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.9.1+cu128 |
| CUDA toolkit (nvcc) | 13.5 | 12.8 |
| gcc | 16.2.1 | 11.4.0 |
| transformers / datasets | 4.36.2 / 2.19.2 | 4.36.2 / 2.19.2 |
| lm-eval-harness (MMLU) | 0.4.0 (+ peft 0.7.1) | 0.4.0 (+ peft 0.7.1) |
| MARLIN | IST-DASLab/marlin `1f25790`, unmodified | same |
| Sparse-MARLIN | IST-DASLab/Sparse-Marlin `69c618a`, unmodified | same |
| Other | numpy, pandas, matplotlib, jupytext, nbconvert, nvidia-ml-py, modal 1.7.0 | same (no modal) |

The paper used a 2024 software stack; ours is newer (see §6).

## 3. Repository layout

```
marlin/            authors' MARLIN repository (unmodified; cloned by the setup commands, not in this repo)
sparse_marlin/     authors' Sparse-MARLIN repository (unmodified; cloned by the setup commands)
data/              C4 validation shard (downloaded by the setup commands; replaces RedPajama)
presentation/      MARLIN_slides.pdf (the talk), slide sources (HTML) and figures
reproduction/
  marlin_reproduction.py / .ipynb   the notebook (jupytext "percent" format; .ipynb is the executed local run)
  repro_utils.py    timing, telemetry, problem generation, perplexity, CUDA-graph decoder
  run_gptq.py       runs the authors' gptq/llama2.py with 4 asserted patches (see DEVIATIONS.md)
  run_marlin_ppl.py perplexity with the real Marlin kernels (original vs fixed), standalone
  run_mmlu.py       runs the authors' gptq/eval.py (lm-eval 0.4.0), optionally with the fixed kernel
  kernel_fix/       our fix for the dense kernel (fixC.diff) + check_fix.py; fixA/fixB = rejected hypotheses
  sparse/           sparse_repro.py (Sparse-MARLIN tests + benchmarks) and kernel_fix/ (fixC_sparse.diff)
  clean_run.sh      runs the notebook headless from a text console (desktop stopped)
  modal_run.py      runs the same code on Modal cloud GPUs, with a budget guard (modal_ledger.csv)
  DEVIATIONS.md     every difference from the paper / authors' code, and why
  run_clean_20261217_0003/   MAIN local results (results/*.csv, figures/*.png, executed notebook)
  results_cloud/<gpu>-<job>/  cloud results (same file names)
  sparse/run_local_20261217_1921/  local Sparse-MARLIN results
  results/, results_run1/, figures*/  earlier local runs with the desktop running (kept for comparison)
```
Not in the repository (too large or recreated by the commands): the Marlin checkpoint
(`reproduction/checkpoints/`, 727 MB), the C4 shard, the paper PDF and a local backup of earlier results.

## 4. Commands

### Setup (local)
```bash
git clone https://github.com/IST-DASLab/marlin && git -C marlin checkout 1f25790
git clone https://github.com/IST-DASLab/Sparse-Marlin sparse_marlin && git -C sparse_marlin checkout 69c618a
conda create -n marlin python=3.12 -y && conda activate marlin
pip install torch                       # we used 2.14.1+cu130; any CUDA build matching your nvcc works
pip install "numpy<2.6" pandas matplotlib transformers==4.36.2 datasets==2.19.2 sentencepiece protobuf \
            accelerate jupytext nbconvert ipykernel nvidia-ml-py tabulate ninja
pip install lm-eval==0.4.0 peft==0.7.1 transformers==4.36.2 datasets==2.19.2   # MMLU only
cd marlin && TORCH_CUDA_ARCH_LIST=8.6 pip install --no-build-isolation . && cd ..
python -m ipykernel install --user --name marlin
# C4 shard used by the authors' datautils (validation file 00000):
wget -P data https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz
```
Do **not** `pip install` the Sparse-MARLIN repository: its package is also called `marlin` and would replace the dense
one. `sparse/sparse_repro.py` compiles it on the fly under a different module name.

### Local reproduction (RTX 3060 Laptop, TinyLlama-1.1B)
```bash
cd reproduction
M=$(python -c "from huggingface_hub import snapshot_download as s; print(s('TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T'))")
# 1. authors' GPTQ variant (~10 min): FP16 baseline, GPTQ INT4 + Marlin checkpoint export, RTN baseline
mkdir -p results/logs checkpoints
SEQLEN=2048 python run_gptq.py $M --wbits 16                 > results/logs/gptq_fp16.log
SEQLEN=2048 python run_gptq.py $M --wbits 4 --save checkpoints/tinyllama > results/logs/gptq_int4.log
SEQLEN=2048 python run_gptq.py $M --wbits 4 --nearest        > results/logs/rtn_int4.log
# 2. the notebook (~12 min): tests, kernel fix, Figs. 1/9/10/11, bench.py, accuracy, end-to-end
bash clean_run.sh                       # or: jupyter nbconvert --to notebook --execute marlin_reproduction.ipynb
# 3. Sparse-MARLIN (~3 min)
cd sparse && python sparse_repro.py     # OUT_DIR=... to choose the output folder
```
`clean_run.sh` writes to a new `run_clean_<date>/` folder and blocks sleep while running (it assumes the conda env
at `~/anaconda3/envs/marlin` and systemd; elsewhere use the `nbconvert` command). For the cleanest timings
start it from a text console with the desktop stopped (`sudo systemctl stop sddm`).

### Cloud reproduction (Modal)
```bash
modal setup                                                         # once
modal secret create huggingface HF_TOKEN=...                        # Llama-2 is gated (Meta licence)
cd reproduction
modal run modal_run.py --gpu A100-80GB --kind kernels               # notebook sections 0-7 (~6 min)
modal run modal_run.py --gpu L4        --kind kernels
modal run modal_run.py --gpu A10G      --kind full --model llama2   # + GPTQ, accuracy, e2e on Llama-2-7B (~40 min)
modal run --detach modal_run.py --gpu A10G --kind mmlu --model llama2 --mmlu-bs 4   # MMLU FP16/orig/fixed (~2 h)
modal run --detach modal_run.py --gpu A100-80GB --kind acc --model llama2-13b      # 13B GPTQ + ppl + MMLU (~80 min)
modal run --detach modal_run.py --gpu A10G      --kind sparse                      # Sparse-MARLIN (~3 min)
```
Results are downloaded to `results_cloud/<gpu>-<kind>[-<model>]/`. Long jobs are also copied to the Modal volume
after every step (they survive a lost client connection). Before each launch, the budget guard reserves the job's
worst case (timeout × a pessimistic $/h) and refuses the launch if the total would pass $20.

## 5. Results next to the paper

All speedups are relative to FP16 PyTorch (cuBLAS), INT4 with group size 128. "Fixed" = the authors' kernel with
our race fix. Paper values from figures are read off the plots (±0.03), except Table 2, which gives exact numbers.

### 5.1 Peak speedup, one 72k×18k layer (paper Fig. 1, A10)

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| **Paper, A10** | 3.87 | 3.87 | 3.87 | 3.89 | 3.89 | 3.82 | 3.09 | 1.55 |
| **Ours, A10** | 3.97 | 3.98 | 3.98 | 3.98 | 3.99 | 3.92 | 2.57 | 1.47 |
| Ours, A100 | 3.77 | 3.75 | 3.77 | 3.76 | 3.77 | 3.29 | 2.07 | 1.25 |
| Ours, L4 | 3.87 | 3.89 | 3.86 | 3.86 | 3.85 | 3.84 | 3.80 | 2.03 |
| **Ours, RTX 3060 Laptop** | 3.82 | 3.81 | 3.78 | 3.75 | 3.72 | 2.44 | 1.44 | 1.17 |
| Ideal (our roofline model), 3060 Laptop | 3.94 | 3.94 | 3.94 | 3.95 | 3.96 | 2.54 | 1.33 | 1.09 |

The fix changes these by −2.4 … +2.2 % (noise level). Small-batch values slightly above 3.87× are expected: 3.87×
is the ratio of bytes read (16 vs 4.125 bits per weight); the time ratio also includes how well each kernel uses
memory bandwidth, and on the A10 MARLIN streams weights ~2.5 % faster than cuBLAS does (519 vs 506 GB/s). The paper
itself shows 3.89× at batch 8–16.

### 5.2 Real layer shapes at batch 16 (paper Fig. 9)

| Model layers | Paper A10 | **Ours A10** | Paper A100 | **Ours A100** | Ours L4 | Ours 3060 Laptop | Paper 3090 |
|---|---|---|---|---|---|---|---|
| Llama 7B | 3.69 | 3.61 | 2.22 | 2.97 | 3.92 | 4.12 | 3.60 |
| Llama 13B | 3.79 | 3.79 | 2.80 | 3.43 | 3.75 | 3.77 | 3.69 |
| Llama 33B | 3.83 | 3.85 | 3.04 | 3.50 | 3.79 | 3.89 | 4.14 |
| Llama 65B | 3.85 | 3.85 | 3.20 | 3.57 | 3.77 | 3.69 | 4.05 |
| Falcon 180B | 3.74 | 3.72 | 3.64 | 3.64 | 3.96 | 3.43 | 4.26 |

### 5.3 Sustained performance (paper Fig. 10, A10 at locked base clock)
Only meaningful on the laptop, which throttles (cloud GPUs cannot be clock-locked without root and did not throttle).
Heat-soaked laptop GPU (no pauses, 62–64 °C): 3.81× at batch 1 and 3.35–3.43× at batch 2–16 (ideal at the
throttled clocks: 3.95/4.65), 2.65× at 32, 1.48× at 64, 1.12× at 128. Like the paper, MARLIN stays close to the ideal
at the lower clock.

### 5.4 Roofline (paper Fig. 11)
`fig11_roofline.png` in each results folder. Same picture as the paper: memory-bound below batch ≈ 20 (laptop) /
≈ 38 (A10), compute-bound above, MARLIN close to both roofs for large matrices. These crossovers use our
*measured* FLOP/B (§1). The slides' critical-batch table uses *datasheet* peaks (A10 125 TFLOP/s / 600 GB/s → ≈ 52,
the paper's “≈ 50”; A100 80GB PCIe 312 TFLOP/s / 1935 GB/s → ≈ 40; L4 ≈ 100) and measured values for the laptop; both bracket the batch where the
measured speedup starts to drop.

### 5.5 End-to-end decode speedup (paper Table 2 / Fig. 14; 64 prompt tokens, time for tokens 2–64)

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| **Paper, A10, Llama-2-7B (vLLM)** | 2.93 | 3.19 | 3.02 | 2.90 | 2.74 | 2.26 | 1.78 | 1.20 |
| **Ours, A10, Llama-2-7B** | 2.84 | 2.74 | 2.67 | 2.56 | 2.42 | 2.13 | 1.59 | 1.18 |
| Paper, RTX 3090, Llama-2-7B | 2.69 | 2.58 | 2.52 | 2.43 | 2.30 | 1.84 | 1.28 | 1.11 |
| Ours, RTX 3060 Laptop, TinyLlama-1.1B | 2.09 | 2.31 | 2.22 | 2.13 | 1.99 | 1.54 | 1.17 | 1.13 |

The fixed kernel gives the same speed (±0.3 %). Our decoder is a CUDA-graph loop with a static KV cache, not vLLM. The
laptop's ceiling is lower (3.28× even if linear layers took no time) because TinyLlama's FP16 LM head and attention
are a larger share of a 1.1B model.

### 5.6 Accuracy (authors' README table; WikiText-2 / second set perplexity, MMLU zero-shot %)

| Model | Setting | Wiki2 ppl | C4 ppl (paper: RedPajama) | MMLU 0-shot |
|---|---|---|---|---|
| **Llama-2-7B** | Paper FP16 → INT4 | 5.12 → 5.27 | 6.14 → 6.30 | 41.80 → 40.07 |
| | Ours FP16 | 5.117 | 7.810 | 41.78 |
| | Ours RTN INT4 | 5.609 | 8.956 | — |
| | Ours GPTQ INT4, exact arithmetic (as the paper's ppl) | 5.264 | 7.999 | — |
| | Ours, **real MARLIN kernel (authors')** | **5.731** | **8.207** | **40.09** (40.56 at batch 8) |
| | Ours, **real MARLIN kernel (fixed)** | **5.263** | **8.000** | **41.41** |
| **Llama-2-13B** | Paper FP16 → INT4 | 4.57 → 4.67 | 5.67 → 5.79 | 52.10 → 51.13 |
| | Ours FP16 | 4.574 | 7.260 | 52.10 |
| | Ours RTN INT4 | 5.029 | 7.866 | — |
| | Ours GPTQ INT4, exact arithmetic | 4.679 | 7.426 | — |
| | Ours, real MARLIN kernel (authors') | 4.721 | 7.438 | 51.32 |
| | Ours, real MARLIN kernel (fixed) | 4.679 | 7.426 | 51.64 |
| TinyLlama-1.1B (local) | FP16 / RTN / GPTQ exact | 7.774 / 8.805 / 8.148 | 11.421 / 13.033 / 11.926 | — |
| | real kernel authors' / fixed | 8.245 / 8.148 | 12.028 / 11.925 | — |

7B runs on the A10, 13B on the A100. FP16 and exact-arithmetic GPTQ match the paper within 0.01 ppl and 0.02 MMLU
points. With the real kernel, the authors' version adds +0.47 ppl on 7B (+0.04 on 13B). On 7B it costs 1.3 MMLU
points more than the fixed version. Its 40.09 is within 0.02 of the published INT4 score. C4 perplexities are not
comparable to the paper's RedPajama column (different dataset).
The MMLU values above are the zero-shot numbers from the authors' repository README. The paper's own Table 1
reports 5-shot MMLU (47.88 → 43.59 for Llama-2-7B); we did not run 5-shot.

### 5.7 Kernel correctness (not in the paper)
60 cases: 5 Llama-7B-like shapes × batch {16, 32, 48, 64, 128, 1024} × all SMs or 1 SM, 10 repeated calls each, error
< 10⁻³ and bit-identical repeats required. The authors' `test.py` passes on every GPU, but its grouped test only
uses batch 16.

| GPU | Authors' kernel | Fix A (barrier before refill) | Fix B (barrier, upstream issue #42) | **Fix C (ours)** |
|---|---|---|---|---|
| RTX 3060 Laptop | 23/60 | 23/60 | 23/60 | **60/60** |
| A10 | 24/60 | 23/60 | 24/60 | **60/60** |
| A100 | 49/60 (32 deterministic) | 54/60 | 56/60 | **60/60** |
| L4 | 29/60 | 29/60 | 29/60 | **60/60** |

**Cause.** With group size 128 and the batch > 16 tile shape (thread_k = 64), two consecutive pipeline stages share
one group of scales. The kernel loads them only into the first stage's shared-memory slot, and both stages read from
there. When the pipeline refills that slot with the next group's scales, warps still working on the second stage can
read the new scales.

**Fix** (`reproduction/kernel_fix/fixC.diff`, 3 lines): every stage loads and reads its own copy of the scales.
Upstream issue #45 reports the symptom (on a Jetson Orin) without a cause or a fix.

### 5.8 Sparse-MARLIN (paper §4, Figs. 12–13): INT4 + 2:4 sparsity

72k×18k layer, speedup vs FP16:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| Sparse-MARLIN, A10 | 5.19 | 5.18 | 5.19 | 5.18 | 5.20 | 5.21 | 3.41 | 2.05 |
| Dense MARLIN (Sparse-Marlin repo's copy), A10 | 3.98 | 3.97 | 3.98 | 3.98 | 3.98 | 3.82 | 2.59 | 1.48 |
| Sparse-MARLIN, RTX 3060 Laptop | 5.24 | 5.24 | 5.25 | 5.25 | 5.03 | 4.57 | 2.61 | 1.93 |
| Dense MARLIN (Sparse-Marlin repo's copy), 3060 Laptop | 3.96 | 3.96 | 3.96 | 3.96 | 3.79 | 2.77 | 1.58 | 1.17 |

- **Ideal:** 16 / 3.125 bits = 5.12× (4-bit values for half the weights, plus 2-bit indices, plus scales).
- **Gain over dense MARLIN:** the paper claims up to 65%. We measure 1.30–1.39× on the A10 and 1.33–1.66× on the
  laptop.
- **Real layer shapes at batch 16:** 4.8–5.0× on the A10, 4.9–5.5× on the laptop.
- **Same bug:** the sparse kernel inherits the scale race. With group size 128 at batch > 16, the authors' kernel
  passes 17/30 cases on the A10 and 9/30 on the laptop. The same 2-hunk fix (`sparse/kernel_fix/fixC_sparse.diff`)
  passes 30/30 on both, with 0 % overhead up to batch 32 and 2–4 % at batch 64–128.

## 6. Differences from the paper and limitations

Full list with reasons: [`reproduction/DEVIATIONS.md`](reproduction/DEVIATIONS.md). The main ones:

- **Hardware.** The assignment laptop GPU has a ~2.5× lower compute-to-bandwidth ratio than the A10, so its speedup
  drops off at batch 32 instead of 64. This is the behaviour the paper's roofline argument predicts.
  - The RTX 3090 and A6000 were not available.
  - We could not disable ECC or lock clocks on the cloud GPUs.
- **Models.**
  - The laptop's 6 GB cannot hold Llama-2-7B in FP16, so local accuracy and end-to-end runs use TinyLlama-1.1B (same
    architecture).
  - Llama-2-7B/13B ran in the cloud. 70B / Falcon-180B (multi-GPU rows of Table 2) were not run because of cost.
- **Data.**
  - The RedPajama sample now requires a login, so the C4 validation shard was used for both calibration and the
    second perplexity set.
  - MMLU ran at batch size 4 (7B) / 8 (13B) instead of 1. FP16 at batch 8 did not fit on the A10, and batch size only
    changes padding.
- **Measurement.**
  - CUDA-event timing (median of 5) instead of wall-clock over 10 calls. The authors' `bench.py` was also run.
  - Weight copies are rotated so that the L2 cache cannot hold them between calls. Without this, the 40–48 MB L2 of
    the A100 and L4 inflates MARLIN's speedup up to 9.8×.
  - The "ideal" curves are our own roofline model; the paper does not define its own.
- **End-to-end.** Our CUDA-graph decoder stands in for vLLM, which today ships a rewritten Marlin. There is no serving
  benchmark (Figs. 15–16), and none of the competitor kernels of Fig. 1 were run.
- **Sparse-MARLIN accuracy (Table 1, INT4 + 2:4 column).** Not reproduced: it needs SparseGPT pruning plus
  knowledge-distillation fine-tuning on synthetic data. Only its speed was measured, with random 2:4 weights.
- **Software.** PyTorch 2.14/CUDA 13.5 locally and 2.9/12.8 in the cloud, versus the paper's 2024 stack.
- **Memory-only workarounds, no effect on results.**
  - The GPTQ evaluation keeps activations on the CPU (out of memory on 6 GB;
    `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` did not help).
  - FP16 and INT4 weights are allocated one after the other in benchmarks.

## 7. Use of AI tools

As the assignment allows, most of the reproduction code was written with an AI coding assistant
(Claude Code, Anthropic), directed and checked by me (Yiğit Eren Durmaz, 333078047).

| Part | Origin |
|---|---|
| `marlin/`, `sparse_marlin/`, `marlin/gptq/` (kernels, GPTQ, `bench.py`, `eval.py`) | the paper's authors; files unmodified (`run_gptq.py` patches 4 lines at run time, see DEVIATIONS.md) |
| `reproduction/*.py`, the notebook, `modal_run.py`, `clean_run.sh`, `sparse/sparse_repro.py` | AI-generated |
| The kernel fix (`kernel_fix/fixC.diff`, `sparse/kernel_fix/fixC_sparse.diff`) and its root-cause analysis | AI-generated, verified by the tests below |
| Our charts, the README and the slides | AI-generated from our result files, reviewed by me |

How the AI-generated code was checked:
- Every kernel output is compared against exact PyTorch math for every shape and batch size (`check_fix.py`, notebook section 2).
- Our pipeline reproduces the paper's own reference numbers where the setup matches: FP16 Llama-2-7B WikiText-2
  perplexity 5.12 (paper 5.12) and zero-shot MMLU 41.78 (authors' README 41.80), GPTQ INT4 perplexity 5.26 (paper 5.27).
- The authors' `bench.py` (only its SM-count lookup adapted) and our timing code give the same speedups.
- All results come from files written by the runs; the tables above were filled from those files.
