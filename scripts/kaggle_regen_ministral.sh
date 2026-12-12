#!/usr/bin/env bash
# Kaggle (2 x T4) : réponses FR/EN régénérées par Ministral-3-8B (TP = 2 : le modèle occupe les 2 GPU).
# 16 500 FR + 6 000 EN (recette E4b : 15 000 + 5 000 après validation et filtres) = 23 shards de 1 000.
# Deux notebooks en parallèle se partagent les shards : PART=0 (shards pairs) et PART=1 (shards impairs).
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé.
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
PART="${PART:?PART=0 ou PART=1}"
BUDGET_H="${BUDGET_H:-10.5}"

python scripts/build_prompts.py --config configs/data/prompts_v1.yaml --out data/prompts > $W/log_prompts.txt 2>&1 \
  || { tail -n 5 $W/log_prompts.txt; exit 1; }
$VPY scripts/vllm_regenerate.py --inputs data/prompts/fr_v1.jsonl data/prompts/en_v1.jsonl --limits 16500 6000 \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tp 2 --part "$PART" --nparts 2 \
  --out $W/regen/ministral_fr_en --time-budget-h "$BUDGET_H" > $W/log_regen_ministral.txt 2>&1
grep -h "=> \|Error" $W/log_regen_ministral.txt | tail -n 15
echo "=> fini : $(cat $W/regen/ministral_fr_en/shard_*.jsonl 2>/dev/null | wc -l) réponses (part $PART)"
