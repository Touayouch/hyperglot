#!/usr/bin/env bash
# Kaggle (2 x T4) : évaluation de M1 et du drafter public economize sur Ministral-3-8B (MT-Bench FR/EN, k = 3 et 5).
# Entrée (EXTRA_KERNELS) : eagle-fr-train-m1-s2.
set -uo pipefail
W=/kaggle/working
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
  --out $W/drafters/economize_ministral || exit 1
HYPERGLOT_RESULTS=$W/results python -u -m hyperglot.eval.run_eval --config configs/experiments/m1_eval.yaml 2>&1 \
  | tee $W/log_m1_eval.txt | grep --line-buffered -E "^=>|Error"
