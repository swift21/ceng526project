"""Helpers for the MARLIN reproduction notebook (timing, GPU telemetry, problem generation,
perplexity evaluation and a minimal CUDA-graph Llama decoder for end-to-end decode timing)."""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import marlin

DEV = torch.device('cuda:0')


# ----------------------------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------------------------
def cuda_time(fn, target_s=0.25, reps=5, max_iters=500):
    """Median per-call runtime (seconds) measured with CUDA events.

    Unlike the authors' bench.py (wall-clock, 10 iterations, no per-iteration sync) we use CUDA
    events and the median of `reps` repetitions, which is more robust on a laptop GPU whose clocks
    move around. Like the authors, we do not synchronize between iterations inside one repetition,
    so kernel-launch overhead is hidden (as in real inference with a full launch queue).
    """
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); fn(); e.record(); e.synchronize()
    one = max(s.elapsed_time(e) / 1e3, 1e-6)
    if one > 0.3:  # very large problems (roofline sweep): keep the total time bounded
        reps = 2
    iters = int(min(max(target_s / reps / one, 1), max_iters))
    ts = []
    for _ in range(reps):
        s.record()
        for _ in range(iters):
            fn()
        e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / 1e3 / iters)
    return float(np.median(ts))


# ----------------------------------------------------------------------------------------------
# GPU telemetry (clocks / temperature / power) so laptop throttling is visible in the results
# ----------------------------------------------------------------------------------------------
try:
    import pynvml
    pynvml.nvmlInit()
    _H = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # pragma: no cover
    pynvml = None


def gpu_state():
    if pynvml is None:
        return {}
    return {
        'sm_clock_mhz': pynvml.nvmlDeviceGetClockInfo(_H, pynvml.NVML_CLOCK_SM),
        'mem_clock_mhz': pynvml.nvmlDeviceGetClockInfo(_H, pynvml.NVML_CLOCK_MEM),
        'temp_c': pynvml.nvmlDeviceGetTemperature(_H, pynvml.NVML_TEMPERATURE_GPU),
        'power_w': pynvml.nvmlDeviceGetPowerUsage(_H) / 1000,
    }


# ----------------------------------------------------------------------------------------------
# Problems (same construction as the authors' bench.py)
# ----------------------------------------------------------------------------------------------
def get_problem(m, n, k, groupsize=128):
    """A: (m,k) fp16 activations; B: packed INT4 weights (random bits, timing only);
    B_ref: (k,n) fp16 weights for the dense baseline; s: group scales; ws: zeroed lock workspace."""
    if groupsize == -1:
        groupsize = k
    A = torch.randn((m, k), dtype=torch.half, device=DEV)
    B = torch.randint(low=-2**31, high=2**31, size=(k * n // 8,), device=DEV, dtype=torch.int32)
    B_ref = torch.randn((k, n), dtype=torch.half, device=DEV)
    C = torch.zeros((m, n), dtype=torch.half, device=DEV)
    s = torch.zeros((k // groupsize, n), dtype=torch.half, device=DEV)
    ws = torch.zeros(n // 128 * 16, dtype=torch.int32, device=DEV)
    torch.cuda.synchronize()
    return A, B, C, B_ref, s, ws


def bytes_fp16(m, n, k):
    return 2 * m * k + 2 * k * n + 2 * m * n


def bytes_int4(m, n, k, groupsize=128):
    g = k if groupsize == -1 else groupsize
    return 2 * m * k + k * n // 2 + 2 * (k // g) * n + 2 * m * n


def bench_pair(m, n, k, groupsize=128, thread_k=-1, thread_n=-1, sms=-1, dense=True, fixed=False):
    """Time FP16 torch.matmul (cuBLAS) and Marlin on the same (m,n,k) problem.
    The FP16 and INT4 weight matrices are allocated one after the other (not both at once) so that the paper's
    72k x 18k problem (2.5 GB FP16 + 0.7 GB INT4) fits next to the desktop on a 6 GB card."""
    if groupsize == -1:
        groupsize = k
    A = torch.randn((m, k), dtype=torch.half, device=DEV)
    C = torch.zeros((m, n), dtype=torch.half, device=DEV)
    t_d = float('nan')
    if dense:
        Bs = [torch.randn((k, n), dtype=torch.half, device=DEV) for _ in range(n_copies(2 * k * n))]
        nxt = _rotate(Bs)
        t_d = cuda_time(lambda: torch.matmul(A, nxt(), out=C))
        del Bs, nxt
        torch.cuda.empty_cache()
    qs = [(torch.randint(low=-2**31, high=2**31, size=(k * n // 8,), device=DEV, dtype=torch.int32),
           torch.zeros((k // groupsize, n), dtype=torch.half, device=DEV)) for _ in range(n_copies(k * n // 2))]
    ws = torch.zeros(n // 128 * 16, dtype=torch.int32, device=DEV)
    nxt = _rotate(qs)
    t_q = cuda_time(lambda: _mul(marlin.marlin_cuda, A, nxt(), C, ws, thread_k, thread_n, sms))
    if fixed:   # same problem through the patched kernel (timed right after, same clocks/thermal state)
        fx = load_fixed_kernel()
        t_f = cuda_time(lambda: _mul(fx, A, nxt(), C, ws, thread_k, thread_n, sms))
    del A, qs, C, ws, nxt
    torch.cuda.empty_cache()
    return (t_d, t_q, t_f) if fixed else (t_d, t_q)


def n_copies(weight_bytes):
    """Number of weight copies to rotate through so that consecutive calls never hit weights left in the L2 cache
    (total >= 3x L2). Needed on GPUs whose L2 is larger than an INT4 layer (L4: 48 MB, A100: 40 MB); in real
    inference consecutive matmuls use different layers' weights, so they always stream from DRAM. 1 on GPUs with
    small L2 (A10: 6 MB, RTX 3060 Laptop: 3 MB) for all but the smallest problems."""
    l2 = getattr(torch.cuda.get_device_properties(0), 'L2_cache_size', 0) or 0
    return max(1, math.ceil(3 * l2 / weight_bytes))


def _rotate(objs):
    i = [0]
    def nxt():
        o = objs[i[0]]
        i[0] = (i[0] + 1) % len(objs)
        return o
    return nxt


def _mul(mod, A, Bs, C, ws, thread_k, thread_n, sms):
    B, s = Bs
    mod.mul(A, B, C, s, ws, thread_k, thread_n, sms, 16)


# ----------------------------------------------------------------------------------------------
# Real-weight correctness check (quantize a random layer, compare Marlin vs fake-quant fp16)
# ----------------------------------------------------------------------------------------------
def quantize_rtn(w_kn, groupsize=128):
    """Symmetric 4-bit RTN of a (k,n) fp16 weight with the Marlin scale convention; returns
    the fake-quantized fp16 weight (k,n) and scales (k//g, n)."""
    k, n = w_kn.shape
    g = k if groupsize == -1 else groupsize
    w = w_kn.float().reshape(k // g, g, n)
    s = w.abs().amax(1, keepdim=True) * 2 / 15
    q = torch.clamp(torch.round(w / s) + 8, 0, 15)
    ref = ((q - 8) * s).reshape(k, n).half()
    return ref, s.reshape(k // g, n).half()


def make_marlin_layer(ref_kn, scales, groupsize=128):
    k, n = ref_kn.shape
    lin = nn.Linear(k, n, bias=False).half().to(DEV)
    lin.weight.data = ref_kn.t().contiguous()
    layer = marlin.Layer(k, n, groupsize=groupsize).to(DEV)
    layer.pack(lin, scales.t().contiguous())
    return layer


# ----------------------------------------------------------------------------------------------
# Model loading / perplexity
# ----------------------------------------------------------------------------------------------
def _skip_init():
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip


def load_fp16_llama(path):
    _skip_init()
    from transformers import LlamaForCausalLM
    model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float16)
    model.config.pretraining_tp = 1
    return model.eval()


def marlin_name_filter(n):
    # identical to the authors' gptq/eval.py
    if 'q_proj' in n or 'k_proj' in n or 'v_proj' in n or 'o_proj' in n:
        return True
    if 'mlp.gate_proj' in n or 'mlp.up_proj' in n or 'mlp.down_proj' in n:
        return True
    return False


def load_marlin_llama(path, checkpoint, groupsize=128):
    """Same procedure as get_llama_marlin() in the authors' gptq/eval.py."""
    model = load_fp16_llama(path)
    marlin.replace_linear(model, marlin_name_filter, groupsize=groupsize)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    return model.eval()


@torch.no_grad()
def perplexity(model, testloader, seqlen):
    """Same metric as llama_eval() in the authors' gptq/llama2.py: each test sample's mean token
    NLL is weighted equally, ppl = exp(mean). Runs the full model on the GPU (incl. Marlin)."""
    nlls = []
    for x in testloader:
        x = x.to(DEV)
        logits = model(x).logits[:, :-1, :].float()
        nlls.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)))
    return math.exp(torch.stack(nlls).mean().item())


# ----------------------------------------------------------------------------------------------
# Minimal Llama decoder with static KV cache, captured as one CUDA graph per batch size.
# This mimics what vLLM does for the decode phase (CUDA graphs + paged/static KV cache), so that
# Python/launch overhead does not hide the linear-layer speedups. It reuses the HF modules'
# weights, so the *same* code path runs FP16 nn.Linear (cuBLAS) or marlin.Layer.
# ----------------------------------------------------------------------------------------------
def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class GraphDecoder:
    def __init__(self, hf_model, batch, max_len=128):
        cfg = hf_model.config
        self.m = hf_model.model
        self.lm_head = hf_model.lm_head
        self.B, self.T = batch, max_len
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = cfg.hidden_size // self.nh
        L = cfg.num_hidden_layers
        theta = getattr(cfg, 'rope_theta', 10000.0)
        inv = 1.0 / (theta ** (torch.arange(0, self.hd, 2, device=DEV).float() / self.hd))
        f = torch.outer(torch.arange(max_len, device=DEV).float(), inv)
        emb = torch.cat((f, f), dim=-1)
        self.cos, self.sin = emb.cos().half(), emb.sin().half()
        self.kc = torch.zeros(L, batch, self.nkv, max_len, self.hd, dtype=torch.half, device=DEV)
        self.vc = torch.zeros_like(self.kc)
        self.tok = torch.zeros(batch, 1, dtype=torch.long, device=DEV)
        self.pos = torch.zeros(1, dtype=torch.long, device=DEV)
        self.ar = torch.arange(max_len, device=DEV)
        self.graph = None

    @torch.no_grad()
    def step(self):
        """One decode step for all `batch` sequences at position self.pos; returns logits."""
        B, nh, nkv, hd = self.B, self.nh, self.nkv, self.hd
        x = self.m.embed_tokens(self.tok)                          # (B,1,H)
        cos = self.cos.index_select(0, self.pos).view(1, 1, 1, hd)
        sin = self.sin.index_select(0, self.pos).view(1, 1, 1, hd)
        mask = (self.ar <= self.pos).view(1, 1, 1, self.T)
        for i, layer in enumerate(self.m.layers):
            at = layer.self_attn
            h = layer.input_layernorm(x)
            q = at.q_proj(h).view(B, 1, nh, hd).transpose(1, 2)
            k = at.k_proj(h).view(B, 1, nkv, hd).transpose(1, 2)
            v = at.v_proj(h).view(B, 1, nkv, hd).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            self.kc[i].index_copy_(2, self.pos, k)
            self.vc[i].index_copy_(2, self.pos, v)
            o = F.scaled_dot_product_attention(q, self.kc[i], self.vc[i], attn_mask=mask, enable_gqa=True)
            x = x + at.o_proj(o.transpose(1, 2).reshape(B, 1, nh * hd))
            h = layer.post_attention_layernorm(x)
            mlp = layer.mlp
            x = x + mlp.down_proj(F.silu(mlp.gate_proj(h)) * mlp.up_proj(h))
        return self.lm_head(self.m.norm(x))                         # (B,1,V)

    def _graph_body(self):
        logits = self.step()
        self.tok.copy_(logits.argmax(-1))   # greedy next token, fed back in-graph
        self.pos.add_(1)
        return logits

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        p0, t0 = self.pos.clone(), self.tok.clone()
        with torch.cuda.stream(s):
            for _ in range(3):
                self._graph_body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self._graph_body()
        self.pos.copy_(p0); self.tok.copy_(t0)

    @torch.no_grad()
    def prefill(self, prompt):
        """Feed the prompt token by token (not timed; decode-phase timing is what we measure)."""
        self.kc.zero_(); self.vc.zero_()
        for t in range(prompt.shape[1]):
            self.pos.fill_(t)
            self.tok.copy_(prompt[:, t:t + 1])
            self.graph.replay()   # writes KV for position t; its greedy token is overwritten except at the end
        # now self.tok holds the first generated token and self.pos == len(prompt)

    @torch.no_grad()
    def time_generation(self, n_tokens):
        """Wall time to generate n_tokens more tokens (graph replays, synchronized at the end)."""
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = []
        for _ in range(n_tokens):
            self.graph.replay()
            out.append(self.tok.clone())
        torch.cuda.synchronize()
        return time.perf_counter() - t, torch.cat(out, 1)


# ----------------------------------------------------------------------------------------------
# Patched kernel (see kernel_fix/): JIT-compiled as a separate module; swap it in/out of `marlin.mul`
# ----------------------------------------------------------------------------------------------
_FIXED = None


def load_fixed_kernel():
    """Compile kernel_fix/marlin_kernel_fixC.cu (per-stage group scales, fixes the groupsize-128 race) once."""
    global _FIXED
    if _FIXED is None:
        from pathlib import Path
        from torch.utils.cpp_extension import load
        d = Path(__file__).resolve().parent / 'kernel_fix'
        cc = torch.cuda.get_device_capability()
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f'{cc[0]}.{cc[1]}')
        _FIXED = load(name='marlin_cuda_fixC', sources=[str(d / 'marlin_cuda.cpp'), str(d / 'marlin_kernel_fixC.cu')],
                      extra_cuda_cflags=['-O3'], verbose=False)
    return _FIXED


class use_kernel:
    """Context manager: route marlin.mul / marlin.Layer through `module` ('original' or the fixed one)."""
    def __init__(self, module):
        import marlin_cuda
        self.module = marlin_cuda if module == 'original' else module

    def __enter__(self):
        self.prev = marlin.marlin_cuda
        marlin.marlin_cuda = self.module

    def __exit__(self, *a):
        marlin.marlin_cuda = self.prev
