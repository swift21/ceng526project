# Deviations from the paper / authors' code (limitations of this reproduction)

None of these are mentioned in the paper (arXiv 2408.11743) or the authors' repository; most were needed to run
on an RTX 3060 Laptop GPU (6 GB) in Dec 2026; Llama-2-7B/13B were later run on cloud GPUs (see README). Every code change is an asserted patch in our own files; the
authors' repository in `../marlin` is unmodified.

| # | What | Paper / authors | Here | Why | Effect on results |
|---|------|-----------------|------|-----|-------------------|
| 1 | GPU | A10 (+3090, A6000, A100) | RTX 3060 Laptop, 30 SMs, 6 GB, 90 W | assignment hardware | different FLOP:byte ratio (~80 vs ~208): speedup falls off at a smaller batch |
| 2 | Model for accuracy / e2e | Llama-2-7B/13B/70B | TinyLlama-1.1B (Llama-2 architecture) | FP16 7B = 13.5 GB > 6 GB VRAM | locally, only the FP16→INT4 *gap* is comparable; Llama-2-7B (A10) and 13B (A100) were run in the cloud with the paper's setup |
| 3 | Calibration + 2nd eval set | RedPajama-1T-Sample | C4 validation shard | RedPajama sample no longer accessible (requires an HF login) | the second perplexity column is C4, not RedPajama |
| 4 | seqlen / dtype | 4096 / fp16 checkpoint | 2048 / fp32 checkpoint cast to fp16 | TinyLlama context and checkpoint format | none for Llama-2 |
| 5 | GPTQ eval memory | all test activations + masks kept on GPU | kept on CPU, moved one sample at a time | OOM on 6 GB in the 1024-document C4 eval; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was tried first and did not help | none (same arithmetic), only slower |
| 6 | `bench.py` SM count | hard-coded for 4 GPUs, else `-1` | queried from the device | `-1` makes the "ideal" shape negative | none |
| 7 | Timing | wall clock, 10 iterations | CUDA events, median of 5 repetitions (+ authors' script also run) | laptop clocks vary | less noise |
| 8 | End-to-end | vLLM integration | own CUDA-graph decode loop, FP16 vs Marlin | FP16 7B baseline doesn't fit; vLLM needs its own torch build and disk space | same mechanism (graph-captured decode); no paged attention, scheduler or server |
| 9 | Sustained performance | GPU locked at base clock | heat-soaked run without cool-down (locked clock only if run as root) | `nvidia-smi -lgc` needs sudo | thermal throttling instead of a fixed base clock |
| 10 | Other kernels in Fig. 1 | exllamav2, AWQ, bitsandbytes, torch-nightly | not run | out of scope / install cost | only Marlin vs FP16 is compared |
| 11 | Sparse-MARLIN (Sec. 4) | 2:4 sparse variant | kernels reproduced (laptop + A10), accuracy not | see #17 | see #17 |
| 12 | Benchmark memory | `bench.py` allocates FP16 and INT4 weights together | allocated one after the other per problem | the paper's 72k×18k matrix (2.5 GB + 0.7 GB) did not fit next to the desktop's ~2 GB VRAM use on the 6 GB card | none (each kernel is timed on its own) |
| 13 | L2-cache effect in benchmarks | `bench.py` calls the same weight matrix back-to-back | rotate through enough weight copies to exceed 3× L2 (FP16 and INT4 alike) | on GPUs with a large L2 (L4 48 MB, A100 40 MB) an INT4 Llama-7B layer (8–44 MB) stays in L2 between calls → Marlin reads weights at "730 GB/s" on a 260 GB/s card (9.8× "speedup") | removes an artificial advantage; no effect for the paper's A10 (6 MB L2) or the 3060 Laptop (3 MB) |
| 14 | Kernel bug | — | authors' kernel has a shared-memory race for groupsize 128 at batch > 16 (wrong, non-deterministic results); we report both the original and our fix (`kernel_fix/fixC.diff`) | found by the extra correctness check | speed unaffected (fix changes speed by −2.4 … +2.2 %, within noise); accuracy with the real kernel: TinyLlama Wiki2 8.24 (original) vs 8.15 (fixed) = fake-quant 8.15 |

## Added after the MMLU / Llama-2-13B cloud runs

| # | Paper / README | Ours | Effect |
|---|---|---|---|
| 15 | MMLU via `eval.py`, lm-eval 0.4.0, default batch size 1 | Same `eval.py` unchanged (wrapped by `run_mmlu.py` only to swap in the fixed kernel / force fp16 load); batch size 4 (7B, A10G: FP16 at batch 8 ran out of memory) and 8 (13B, A100) | Batch size only changes padding; FP16 scores match the README (41.78 vs 41.80, 52.10 vs 52.10). The authors' kernel gave 40.56 at batch 8 and 40.09 at batch 4 on 7B: its error depends on batch shape and is nondeterministic |
| 16 | Llama-2-13B GPTQ + eval | Same pipeline on an A100-80GB (cloud), C4 instead of RedPajama | Wiki2 4.574 → 4.679 vs paper 4.57 → 4.67 |
| 17 | Sparse-MARLIN (Sec. 4, Figs. 12–13) | authors' Sparse-Marlin repo, unmodified, JIT-built under another module name (its package name clashes with dense MARLIN); our timing method (CUDA events, L2 rotation); random 2:4 weights | speed only — accuracy of INT4+2:4 (Table 1) needs SparseGPT pruning + knowledge-distillation fine-tuning, not reproduced; no locked-clock run (Fig. 13) | the same groupsize-128 scale race exists in the sparse kernel (9/30 cases pass at batch > 16); the same 2-hunk fix makes it 30/30 |
