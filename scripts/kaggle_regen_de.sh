#!/usr/bin/env bash
# Kaggle (2 x T4) : 2e langue, données allemandes de bout en bout.
#   1. prompts natifs DE (configs/data/prompts_de_v1.yaml) + pool anglais v1 (pour l'exclure de la traduction) ;
#   2. traduction EN -> DE de prompts UltraChat par Qwen3-4B, un process par GPU ;
#   3. régénération des réponses DE par Qwen3-4B, un process par GPU (sortie regen/qwen3_4b_de).
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé (venv /tmp/vllm_env).
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
N_TR="${N_TR:-11000}"
BUDGET_H="${BUDGET_H:-9.0}"
LIMIT="${LIMIT:-}"   # petit test : LIMIT=20

uv pip install -q --python "$VPY" datasets pyyaml || exit 1

python scripts/build_prompts.py --config configs/data/prompts_v1.yaml --out data/prompts || exit 1
python scripts/build_prompts.py --config configs/data/prompts_de_v1.yaml --out data/prompts || exit 1

mkdir -p "$W/prompts"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g "$VPY" scripts/translate_prompts.py --n "$N_TR" --out "$W/prompts/de_tr_v1.jsonl" \
    --part $g --nparts 2 --exclude data/prompts/en_v1.jsonl ${LIMIT:+--limit $LIMIT} \
    > "$W/log_translate_$g.txt" 2>&1 &
done
wait
grep -h -E "gardes|part [01]/" "$W"/log_translate_*.txt | sed 's/^/=> traduction : /'
ls "$W"/prompts/de_tr_v1.part0.jsonl "$W"/prompts/de_tr_v1.part1.jsonl >/dev/null || { echo "=> Error : traduction absente"; exit 1; }
cp "$W"/prompts/*.jsonl data/prompts/ && cp data/prompts/de_v1.jsonl "$W/prompts/"

for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g "$VPY" scripts/vllm_regenerate.py \
    --inputs data/prompts/de_v1.jsonl data/prompts/de_tr_v1.part0.jsonl data/prompts/de_tr_v1.part1.jsonl \
    --model Qwen/Qwen3-4B --out "$W/regen/qwen3_4b_de" --part $g --nparts 2 --time-budget-h "$BUDGET_H" \
    ${LIMIT:+--limit $LIMIT} > "$W/log_regen_de_$g.txt" 2>&1 &
done
wait
tail -n 3 "$W"/log_regen_de_*.txt | sed 's/^/=> régénération : /'
echo "=> fini : $(cat "$W"/regen/qwen3_4b_de/shard_*.jsonl 2>/dev/null | wc -l) réponses DE"
