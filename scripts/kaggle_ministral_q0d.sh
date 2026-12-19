#!/usr/bin/env bash
# Kaggle (2 x T4) : Q0d Ministral-3-8B, environ 30 min. Entraînement seul (Q0b a validé la régénération et l'évaluateur).
# Entrée : sortie du notebook eagle-fr-ministral-q0b (shard 0 régénéré), via EXTRA_KERNELS.
set -uo pipefail
W=/kaggle/working
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
  --out $W/drafters/economize_ministral || exit 1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5 > $W/mem_q0d_train.txt &
SMI=$!
python -u -m hyperglot.train.train_online --config configs/experiments/q0d_ministral_train.yaml > $W/log_q0d_train.txt 2>&1
kill $SMI
echo "=> train : $(grep -h -E '^pas |=> fin|Error' $W/log_q0d_train.txt | tail -n 4 | tr '\n' ' ')"
echo "=> mémoire max (Mo) : GPU0 $(awk -F', ' '$1==0{gsub(/ MiB/,"",$2); if($2+0>m)m=$2+0} END{print m}' $W/mem_q0d_train.txt) / GPU1 $(awk -F', ' '$1==1{gsub(/ MiB/,"",$2); if($2+0>m)m=$2+0} END{print m}' $W/mem_q0d_train.txt)"
