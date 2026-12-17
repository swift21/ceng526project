"""Run the MARLIN reproduction notebook on a Modal cloud GPU, with a hard budget guard.

    modal run modal_run.py --gpu A100-80GB --kind kernels          # sections 0-7 (kernel benchmarks)
    modal run modal_run.py --gpu A10G --kind full --model llama2    # + GPTQ accuracy + end-to-end on Llama-2-7B
    modal run modal_run.py --gpu A10G --kind full --model tinyllama # same, TinyLlama-1.1B (no HF token needed)
    modal run modal_run.py --gpu A10G --kind mmlu --model llama2    # MMLU 0-shot (authors' eval.py): FP16 / Marlin / Marlin-fixed
    modal run modal_run.py --gpu A100-80GB --kind acc --model llama2-13b  # GPTQ + Marlin-kernel ppl + MMLU, no kernel benchmarks

Results are downloaded to results_cloud/<tag>/ (executed notebook, CSVs, figures, logs).

Budget guard: before launching, the *worst-case* cost of the job (its hard timeout x a pessimistic $/h) is added
to everything already spent according to modal_ledger.csv; if that exceeds BUDGET_CAP_USD the job is refused.
After the job, its measured wall time (includes queueing and container start, so it overestimates) is logged.
"""
import csv
import datetime as dt
import io
import os
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
BUDGET_CAP_USD = 20.0      # user has $30 of credit; keep >= $10 headroom for estimation error
# Pessimistic $/hour per GPU *including* CPU + RAM of the container (Modal list GPU prices are lower:
# roughly A10G 1.10, L4 0.80, A100-80GB 2.50, H100 3.95 per hour in 2024-25)
PRICE_PER_H = {'A10G': 1.50, 'L4': 1.20, 'A100-40GB': 2.60, 'A100-80GB': 3.20}
TIMEOUT_MIN = {'kernels': 45, 'full': 150, 'mmlu': 150, 'acc': 130, 'sparse': 40}
MEM_MB = {'llama2-13b': 65536}           # 13B fp16 is 26 GB; GPTQ loads it into CPU RAM first
MEM_SURCHARGE_PER_H = 0.35               # pessimistic extra $/h for 64 GB instead of 32 GB RAM
LEDGER = HERE / 'modal_ledger.csv'
MODELS = {'tinyllama': ('TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T', 2048, 'TinyLlama-1.1B'),
          'llama2': ('meta-llama/Llama-2-7b-hf', 4096, 'Llama-2-7B'),
          'llama2-13b': ('meta-llama/Llama-2-13b-hf', 4096, 'Llama-2-13B')}

image = (
    modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04', add_python='3.12')
    .apt_install('git', 'build-essential')
    .env({'CC': 'gcc', 'CXX': 'g++'})   # Modal's Python is clang-built; the CUDA image ships gcc
    .pip_install('torch==2.9.1', index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('numpy<2.3', 'pandas', 'matplotlib', 'transformers==4.36.2', 'datasets==2.19.2', 'sentencepiece',
                 'protobuf', 'accelerate', 'jupytext', 'nbconvert', 'ipykernel', 'nvidia-ml-py', 'tabulate',
                 'setuptools', 'ninja', 'wheel', 'huggingface_hub')
    # the authors tested eval.py with lm-eval-harness 0.4.0; pin its deps so nothing above gets upgraded
    .pip_install('lm-eval==0.4.0', 'peft==0.7.1', 'transformers==4.36.2', 'datasets==2.19.2', 'torch==2.9.1',
                 extra_index_url='https://download.pytorch.org/whl/cu128')
    .add_local_dir(HERE.parent / 'marlin', '/root/marlin', copy=True, ignore=['**/build/**', '**/*.egg-info/**'])
    .env({'TORCH_CUDA_ARCH_LIST': '8.0;8.6;8.9'})
    .run_commands('cd /root/marlin && pip install --no-build-isolation .',
                  'python -m ipykernel install --name marlin --display-name "Python (marlin)"')
    .add_local_file(HERE.parent / 'data' / 'c4-validation.00000-of-00008.json.gz', '/root/data/c4-validation.00000-of-00008.json.gz')
    .add_local_file(HERE / 'repro_utils.py', '/root/reproduction/repro_utils.py')
    .add_local_file(HERE / 'run_gptq.py', '/root/reproduction/run_gptq.py')
    .add_local_file(HERE / 'run_mmlu.py', '/root/reproduction/run_mmlu.py')
    .add_local_file(HERE / 'run_marlin_ppl.py', '/root/reproduction/run_marlin_ppl.py')
    .add_local_file(HERE / 'marlin_reproduction.py', '/root/reproduction/marlin_reproduction.py')
    .add_local_dir(HERE / 'kernel_fix', '/root/reproduction/kernel_fix', ignore=['*.diff', '__pycache__'])
    .add_local_dir(HERE.parent / 'sparse_marlin', '/root/sparse_marlin', ignore=['.git/**', '**/build/**'])
    .add_local_file(HERE / 'sparse' / 'sparse_repro.py', '/root/reproduction/sparse/sparse_repro.py')
    .add_local_dir(HERE / 'sparse' / 'kernel_fix', '/root/reproduction/sparse/kernel_fix', ignore=['*.diff'])
)
app = modal.App('marlin-repro', image=image)
vol = modal.Volume.from_name('marlin-repro-cache', create_if_missing=True)


def _secrets():
    try:
        s = modal.Secret.from_name('huggingface')
        s.hydrate()
        return [s]
    except Exception:
        return []


@app.function(volumes={'/cache': vol}, memory=32768, cpu=4.0, timeout=max(TIMEOUT_MIN.values()) * 60, secrets=_secrets())
def job(cfg: dict) -> bytes:
    import subprocess
    out = Path('/root/out'); (out / 'results' / 'logs').mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OUT_DIR=str(out), HF_HOME='/cache/hf', MARLIN_COMMIT='1f25790',
               C4_FILE='/root/data/c4-validation.00000-of-00008.json.gz', PYTHONUNBUFFERED='1',
               REPRO_DIR='/root/reproduction', MARLIN_REPO='/root/marlin')
    rep = '/root/reproduction'
    # copy results to the volume after every step: survives a container timeout or a lost client connection
    keep = Path('/cache/results') / f'{cfg["kind"]}-{cfg["model"]}-bs{cfg.get("mmlu_bs", 8)}'

    def run(cmd, log):
        print('>>', cmd, flush=True)
        with open(out / 'results' / 'logs' / log, 'w') as f:
            r = subprocess.run(cmd, shell=True, cwd=rep, env=env, stdout=f, stderr=subprocess.STDOUT)
        print('   exit', r.returncode, flush=True)
        if cfg['kind'] in ('mmlu', 'acc', 'sparse'):
            subprocess.run(f'mkdir -p {keep} && cp -r {out}/results/. {keep}/', shell=True)
            vol.commit()
        return r.returncode

    run('nvidia-smi', 'nvidia_smi.log')
    env.update(RUN_ACCURACY='0', RUN_E2E='0')
    if cfg['kind'] in ('full', 'mmlu', 'acc'):
        repo_id, seqlen, name = MODELS[cfg['model']]
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo_id, allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'],
                                 token=os.environ.get('HF_TOKEN'))
        vol.commit()
        ck_dir = Path('/cache/ckpt') / cfg['model']; ck_dir.mkdir(parents=True, exist_ok=True)
        ckpt = ck_dir / f'{cfg["model"]}.marlin.g128'
        env.update(SEQLEN=str(seqlen), MODEL=path, MODEL_NAME=name, CKPT=str(ckpt),
                   GPTQ_LOGS=str(out / 'results' / 'logs'), RUN_ACCURACY='1', RUN_E2E='1')
        # GPTQ is the expensive step: cache checkpoint + logs on the volume so a retry does not redo it
        steps = [('--wbits 16', 'gptq_fp16.log'), (f'--wbits 4 --save {ck_dir}/{cfg["model"]}', 'gptq_int4.log'),
                 ('--wbits 4 --nearest', 'rtn_int4.log')]
        if cfg['kind'] == 'mmlu':
            steps = steps[1:2]                       # only the checkpoint is needed (normally cached)
        for args, log in steps:
            cached = ck_dir / log
            if cached.exists() and (log != 'gptq_int4.log' or ckpt.exists()):
                (out / 'results' / 'logs' / log).write_text(cached.read_text()); print('cached', log); continue
            if run(f'python run_gptq.py {path} {args}', log) == 0:
                cached.write_text((out / 'results' / 'logs' / log).read_text()); vol.commit()
    if cfg['kind'] == 'sparse':
        env.update(SPARSE_REPO='/root/sparse_marlin', SPARSE_MARLIN_COMMIT=cfg.get('sparse_commit', ''))
        run('python -u sparse/sparse_repro.py', 'sparse_repro.log')
    elif cfg['kind'] in ('mmlu', 'acc'):
        if cfg['kind'] == 'acc':
            run(f'python run_marlin_ppl.py {path} {ckpt} {out}/results/accuracy_marlin_kernel.csv', 'marlin_ppl.log')
        (out / 'results' / 'mmlu').mkdir(exist_ok=True)
        runs = [('fp16', ''), ('marlin_original', '--kernel original'), ('marlin_fixed', '--kernel fixed')]
        if cfg.get('mmlu_only'):
            runs = [r for r in runs if r[0] in cfg['mmlu_only'].split(',')]
        for tag, kflag in runs:
            ck = f' --marlin_checkpoint {ckpt}' if tag != 'fp16' else ''
            run(f'python run_mmlu.py {kflag} --model hf --model_args pretrained={path},dtype=float16 --tasks mmlu '
                f'--batch_size {cfg.get("mmlu_bs", 8)}{ck} --output_path {out}/results/mmlu/{tag}.json', f'mmlu_{tag}.log')
    else:
      run('jupytext --to ipynb marlin_reproduction.py -o /root/out/marlin_reproduction.ipynb', 'jupytext.log')
      run('jupyter nbconvert --to notebook --execute --inplace --allow-errors --ExecutePreprocessor.timeout=-1 '
        '--ExecutePreprocessor.kernel_name=marlin /root/out/marlin_reproduction.ipynb', 'notebook_run.log')
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        t.add(out, arcname='.')
    return buf.getvalue()


def _spent():
    if not LEDGER.exists():
        return 0.0
    return sum(float(r['est_cost_usd']) for r in csv.DictReader(open(LEDGER)))


FIELDS = ['date', 'tag', 'gpu', 'kind', 'model', 'wall_min', 'est_cost_usd', 'status']


def _rows():
    return list(csv.DictReader(open(LEDGER))) if LEDGER.exists() else []


def _write(rows):
    with open(LEDGER, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _log(row, replace_date=None):
    """Append a row, or replace the reservation row (same date) once the job has finished."""
    rows = [r for r in _rows() if r['date'] != replace_date]
    rows.append(row)
    _write(rows)


@app.local_entrypoint()
def main(gpu: str = 'A10G', kind: str = 'kernels', model: str = 'tinyllama', dry_run: bool = False,
         mmlu_only: str = '', mmlu_bs: int = 8):
    assert gpu in PRICE_PER_H and kind in TIMEOUT_MIN and model in MODELS
    timeout = TIMEOUT_MIN[kind] if not mmlu_only else 50 * len(mmlu_only.split(','))
    mem = MEM_MB.get(model, 32768) if kind != 'kernels' else 32768
    price = PRICE_PER_H[gpu] + (MEM_SURCHARGE_PER_H if mem > 32768 else 0)
    worst = timeout / 60 * price + 0.10            # +$0.10 for image build / CPU time
    spent = _spent()
    print(f'[budget] spent so far (est.) ${spent:.2f}; this job worst case ${worst:.2f}; cap ${BUDGET_CAP_USD:.2f}')
    if spent + worst > BUDGET_CAP_USD:
        raise SystemExit('[budget] REFUSED: would exceed the cap')
    if kind != 'kernels' and model.startswith('llama2') and not _secrets():
        raise SystemExit("Llama-2 needs the Modal secret 'huggingface' (HF_TOKEN) with access to meta-llama/Llama-2-7b-hf")
    if dry_run:
        return
    tag = f'{gpu.lower()}-{kind}' + (f'-{model}' if kind not in ('kernels', 'sparse') else '') + (f'-{mmlu_only}' if mmlu_only else '')
    # reserve the worst case *before* launching, so that concurrently launched jobs see each other
    start = dt.datetime.now().isoformat(timespec='seconds')
    _log({'date': start, 'tag': tag, 'gpu': gpu, 'kind': kind, 'model': model if kind not in ('kernels', 'sparse') else '',
          'wall_min': '', 'est_cost_usd': round(worst, 2), 'status': 'RUNNING (worst case reserved)'})
    t0 = time.time()
    status = 'ok'
    try:
        data = job.with_options(gpu=gpu, timeout=timeout * 60, memory=mem).remote({'kind': kind, 'model': model, 'mmlu_only': mmlu_only, 'mmlu_bs': mmlu_bs,
                         'sparse_commit': '69c618a'})
        dst = HERE / 'results_cloud' / tag
        dst.mkdir(parents=True, exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(data), mode='r:gz').extractall(dst, filter='data')
        print('[done] results in', dst)
    except Exception as e:
        status = f'error: {type(e).__name__}'
        raise
    finally:
        hours = (time.time() - t0) / 3600
        _log({'date': start, 'tag': tag, 'gpu': gpu, 'kind': kind,
              'model': model if kind not in ('kernels', 'sparse') else '', 'wall_min': round(hours * 60, 1),
              'est_cost_usd': round(hours * price + 0.10, 2), 'status': status}, replace_date=start)
        print(f'[budget] this job ~${hours * price + 0.10:.2f}; total est. ${_spent():.2f} of ${BUDGET_CAP_USD:.2f} cap')
