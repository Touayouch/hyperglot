#!/usr/bin/env bash
# Kaggle (2 x T4) : vitesse vLLM de Ministral-3-8B seul, avec economize et avec M1 (MT-Bench 1er tour, 40 FR + 40 EN, k = 3).
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé. Entrée (EXTRA_KERNELS) : eagle-fr-train-m1-s2.
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
M=mistralai/Ministral-3-8B-Instruct-2512-BF16
python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
  --out $W/drafters/economize_ministral || exit 1
S="$VPY scripts/vllm_speed.py --target $M --tp 2 --k 3 --n-per-lang 40 --langs fr en --out $W/results/speed_m1"
# Avec drafter (428M) : 0,93 de la mémoire et contexte 3 072 (Q0), sinon plus de place pour le cache KV.
D="--gpu-mem 0.93 --max-model-len 3072"
$S --name ministral_base $D > $W/log_speed_base.txt 2>&1; grep -h "=> \|Error" $W/log_speed_base.txt | tail -n 6
$S --name ministral_economize --drafter $W/drafters/economize_ministral $D > $W/log_speed_eco.txt 2>&1
grep -h "=> \|Error" $W/log_speed_eco.txt | tail -n 6
$S --name ministral_m1 --drafter m1_ministral_fr15k_en5k/drafter $D > $W/log_speed_m1.txt 2>&1
grep -h "=> \|Error" $W/log_speed_m1.txt | tail -n 6
