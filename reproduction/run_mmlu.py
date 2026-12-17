"""Run the authors' lm-eval wrapper (marlin/gptq/eval.py, lm-eval-harness 0.4.0) unchanged,
optionally routing the Marlin layers through our fixed kernel (kernel_fix/marlin_kernel_fixC.cu).

    python run_mmlu.py --kernel {original,fixed} <eval.py args...>

Without --marlin_checkpoint, eval.py evaluates the FP16 baseline (--kernel is then irrelevant).
"""
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('MARLIN_REPO', HERE.parent / 'marlin'))

kernel = 'original'
if sys.argv[1:2] == ['--kernel']:
    kernel = sys.argv[2]
    del sys.argv[1:3]
assert kernel in ('original', 'fixed'), kernel

import marlin  # noqa: E402
if kernel == 'fixed':
    sys.path.insert(0, str(HERE))
    import repro_utils as U
    marlin.marlin_cuda = U.load_fixed_kernel()   # marlin.mul looks the module up at call time
    print('[run_mmlu] Marlin layers use the FIXED kernel (marlin_cuda_fixC)', flush=True)
else:
    print('[run_mmlu] Marlin layers use the authors\' kernel', flush=True)

# eval.py loads the Marlin model with torch_dtype='auto'; Llama-2 is stored in fp16 so that is a no-op there,
# but TinyLlama is stored in fp32, which the fp16-only Marlin layers cannot consume -> force fp16 (same as run_gptq.py)
import torch  # noqa: E402
import transformers  # noqa: E402
_orig_fp = transformers.LlamaForCausalLM.from_pretrained.__func__
transformers.LlamaForCausalLM.from_pretrained = classmethod(
    lambda cls, *a, **kw: _orig_fp(cls, *a, **{**kw, 'torch_dtype': torch.float16}))

sys.path.insert(0, str(REPO / 'gptq'))
sys.argv[0] = str(REPO / 'gptq' / 'eval.py')
runpy.run_path(sys.argv[0], run_name='__main__')
