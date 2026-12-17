"""Run the authors' MARLIN-GPTQ script (marlin/gptq/llama2.py) with three small, explicit patches.

The authors' script targets Llama-2 (fp16 checkpoints, 4096 context) and calibrates on
RedPajama-Data-1T-Sample. On this machine we use TinyLlama-1.1B (same Llama-2 architecture
and tokenizer), so we patch, *without editing the authors' files*:

  1. seqlen   : `model.seqlen = 4096` (hard-coded for Llama-2)  ->  $SEQLEN (2048 for TinyLlama)
  2. dtype    : `torch_dtype='auto'` (TinyLlama ckpt is fp32)     ->  torch.float16 (Marlin needs fp16;
                Llama-2 checkpoints are already fp16, so this is a no-op for the paper's setting)
  3. dataset  : 'togethercomputer/RedPajama-Data-1T-Sample' now requires an HF login, so the
                'red' loader is redirected to the public C4 validation shard ($C4_FILE). The loader
                logic itself (1024 held-out documents, variable-length samples <= seqlen) is unchanged.
                => in this script's output, the "red" perplexity is really a *C4* perplexity.
  4. memory   : llama_eval keeps all test activations/masks on the GPU (OOM on 6 GB) -> kept on CPU,
                moved to GPU one sample at a time (same arithmetic, same result, slower).

Usage (same arguments as the authors' llama2.py):
    SEQLEN=2048 C4_FILE=... python run_gptq.py MODEL [--wbits 4] [--nearest] [--save path]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GPTQ_DIR = os.path.join(HERE, '..', 'marlin', 'gptq')
SEQLEN = int(os.environ.get('SEQLEN', 2048))
C4_FILE = os.environ.get('C4_FILE', os.path.join(HERE, '..', 'data', 'c4-validation.00000-of-00008.json.gz'))

sys.path.insert(0, GPTQ_DIR)

# --- patch 3: redirect RedPajama -> C4 (monkeypatch datasets.load_dataset) ---
import datasets
_load_dataset = datasets.load_dataset
def _patched_load_dataset(name, *args, **kwargs):
    if name == 'togethercomputer/RedPajama-Data-1T-Sample':
        print(f'[run_gptq] NOTE: RedPajama sample is gated -> using C4 shard {os.path.basename(C4_FILE)}')
        return _load_dataset('json', data_files=C4_FILE, split='train')
    return _load_dataset(name, *args, **kwargs)
datasets.load_dataset = _patched_load_dataset

# --- patches 1+2: source-level replacement in llama2.py, asserted so nothing silently changes ---
path = os.path.join(GPTQ_DIR, 'llama2.py')
src = open(path).read()
for old, new in [
    ("model.seqlen = 4096", f"model.seqlen = {SEQLEN}"),
    ("torch_dtype='auto'", "torch_dtype=torch.float16"),
]:
    assert src.count(old) == 1, f'patch target not found exactly once: {old!r}'
    src = src.replace(old, new)

# --- patch 4 (memory only, numerically identical): llama_eval keeps every test sample's hidden states and
# attention mask on the GPU at once (1024 C4 docs -> OOM on a 6 GB card). Keep them in CPU RAM and move one
# sample at a time to the GPU. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True was tried first and did not help.
# Not mentioned in the paper or repo -- listed as a deviation in DEVIATIONS.md.
head, ev = src.split('def llama_eval', 1)
ev, tail = ev.split('def llama_pack', 1)
for old, new in [
    ("inps.append(inp)", "inps.append(inp.cpu())"),
    ("attention_masks.append(kwargs['attention_mask'])",
     "attention_masks.append(None if kwargs['attention_mask'] is None else kwargs['attention_mask'].cpu())"),
    ("inps[j] = layer(inps[j], attention_mask=attention_masks[j], position_ids=position_ids[j])[0]",
     "inps[j] = layer(inps[j].to(dev), attention_mask=None if attention_masks[j] is None else attention_masks[j].to(dev), "
     "position_ids=position_ids[j])[0].cpu()"),
    ("hidden_states = inps[i]", "hidden_states = inps[i].to(dev)"),
]:
    assert ev.count(old) == 1, f'eval patch target not found exactly once: {old!r}'
    ev = ev.replace(old, new)
src = head + 'def llama_eval' + ev + 'def llama_pack' + tail

sys.argv = [path] + sys.argv[1:]
exec(compile(src, path, 'exec'), {'__name__': '__main__', '__file__': path})
