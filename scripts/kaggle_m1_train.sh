#!/usr/bin/env bash
# Kaggle (2 x T4) : entraînement M1 (drafter Ministral-3-8B).
# Entrées (EXTRA_KERNELS) : eagle-fr-regen-ministral-0 et -1, plus eagle-fr-train-m1c pour la reprise, lancée avec
# CONFIG=configs/experiments/m1_ministral_fr15k_en5k_s2.yaml bash scripts/kaggle_m1_train.sh
set -uo pipefail
W=/kaggle/working
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
  --out $W/drafters/economize_ministral || exit 1
python -u -m hyperglot.train.train_online --config "${CONFIG:-configs/experiments/m1_ministral_fr15k_en5k.yaml}" 2>&1 \
  | tee $W/log_m1_train.txt | grep --line-buffered -E "^Données|^Entraînement|^pas |^=>|Error"
