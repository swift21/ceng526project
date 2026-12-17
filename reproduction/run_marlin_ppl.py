"""Perplexity of an exported Marlin checkpoint with the REAL Marlin kernels in every linear layer,
authors' kernel vs our fixed kernel (same procedure as section 8 of the notebook, as a standalone script
for models we only evaluate in the cloud, e.g. Llama-2-13B).

    SEQLEN=4096 C4_FILE=... python run_marlin_ppl.py MODEL_DIR CHECKPOINT OUT.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('MARLIN_REPO', HERE.parent / 'marlin'))
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / 'gptq'))
import marlin  # noqa: E402
import repro_utils as U  # noqa: E402

model_dir, ckpt, out_csv = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
SEQLEN = int(os.environ.get('SEQLEN', 4096))
C4_FILE = os.environ['C4_FILE']

import datasets as _ds  # noqa: E402
_orig_load = _ds.load_dataset
_ds.load_dataset = lambda name, *a, **k: (_orig_load('json', data_files=C4_FILE, split='train')
                                          if name == 'togethercomputer/RedPajama-Data-1T-Sample' else _orig_load(name, *a, **k))
import datautils  # noqa: E402
_, wiki_test = datautils.get_loaders('wikitext2', seed=0, model=model_dir, seqlen=SEQLEN)
_, c4_test = datautils.get_loaders('red', nsamples=0, seed=0, model=model_dir, seqlen=SEQLEN)

fixed = U.load_fixed_kernel()
mq = U.load_marlin_llama(model_dir, ckpt).to(U.DEV)
print(sum(isinstance(m, marlin.Layer) for m in mq.modules()), 'Marlin layers', flush=True)
rows = {}
for label, kern in [('GPTQ INT4 g128 (Marlin kernel, original)', 'original'), ('GPTQ INT4 g128 (Marlin kernel, fixed)', fixed)]:
    with U.use_kernel(kern):
        rows[label] = {'WikiText2': U.perplexity(mq, wiki_test, SEQLEN), 'C4': U.perplexity(mq, c4_test, SEQLEN)}
    print(label, rows[label], flush=True)
pd.DataFrame(rows).T.to_csv(out_csv)
print('wrote', out_csv)
