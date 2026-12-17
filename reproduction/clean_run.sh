#!/usr/bin/env bash
# Clean local MARLIN run on the RTX 3060 Laptop, meant to be started from a text console (TTY)
# with the desktop stopped (no compositor / browser on the GPU -> more free VRAM, less timing noise).
#
#   bash ~/Desktop/cc/marlin/reproduction/clean_run.sh
#
# Writes everything to a NEW folder run_clean_<date>/ (results/, figures/, executed notebook);
# existing results are never touched. Takes ~12 min (notebook only; GPTQ checkpoints must exist). Sleep and lid-close suspend are blocked while it runs.
set -u
cd "$(dirname "$(readlink -f "$0")")"
HERE=$PWD
OUT=$HERE/run_clean_$(date +%Y%m%d_%H%M)
mkdir -p "$OUT/results/logs"
export PATH=$HOME/anaconda3/envs/marlin/bin:$PATH
export OUT_DIR=$OUT REPRO_DIR=$HERE GPTQ_LOGS=$HERE/results/logs   # reuse the existing TinyLlama GPTQ logs/checkpoint
LOG=$OUT/results/logs

{ date; echo; nvidia-smi; echo; free -h; echo; uptime; cat /sys/class/power_supply/*/online 2>/dev/null | sed 's/^/AC online: /'; } > "$LOG/system_before.log"
echo "== clean run -> $OUT"
echo "   GPU memory in use before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
echo "   started $(date +%H:%M); expect ~40 min. Progress: tail -f $LOG/notebook_run.log"

jupytext --to ipynb marlin_reproduction.py -o "$OUT/marlin_reproduction.ipynb" > "$LOG/jupytext.log" 2>&1
systemd-inhibit --what=sleep:idle:handle-lid-switch --who="MARLIN reproduction" --why="benchmark running" --mode=block \
  jupyter nbconvert --to notebook --execute --inplace --allow-errors --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=marlin "$OUT/marlin_reproduction.ipynb" > "$LOG/notebook_run.log" 2>&1
rc=$?

{ date; echo; nvidia-smi; echo; free -h; } > "$LOG/system_after.log"
nerr=$(grep -c '"output_type": "error"' "$OUT/marlin_reproduction.ipynb")
echo "exit=$rc errors_in_notebook=$nerr finished=$(date +%H:%M)" | tee "$OUT/DONE"
echo
echo "Done. To get the desktop back:  sudo systemctl start sddm   (or just reboot)"
