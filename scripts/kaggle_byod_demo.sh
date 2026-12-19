#!/usr/bin/env bash
# Kaggle (2 x T4) : test de bout en bout de l'outil `hyperglot` (« apportez vos données ») sur un cas RAG français.
#   données PIAF -> prepare -> regen (vLLM, 2 GPU) -> config (départ : drafter E4b) -> train -> eval (2 GPU).
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé (venv /tmp/vllm_env) ; sortie du notebook eagle-fr-train-e4b
# montée en entrée (drafter de départ).
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
D="$W/byod_rag"
TARGET=Qwen/Qwen3-4B
BUDGET_H="${BUDGET_H:-3.0}"

python scripts/make_rag_demo.py --out "$W/rag" || exit 1
python -m hyperglot.cli prepare --prompts "$W/rag/train.jsonl" --test-prompts "$W/rag/test.jsonl" --n-test 0 --out "$D" || exit 1

for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -m hyperglot.cli regen --dir "$D" --target $TARGET --python "$VPY" \
    --part $g --nparts 2 --time-budget-h 2.0 > "$W/log_byod_regen_$g.txt" 2>&1 &
done
wait
grep -h "=> shard" "$W"/log_byod_regen_*.txt | sed 's/^/=> regen : /'

# Drafter de départ : INIT=e4b (sortie du notebook eagle-fr-train-e4b montée en entrée, vocab gardé) ou, par défaut,
# le drafter public AngelSlim avec un vocab reconstruit sur les réponses du domaine (entreprise sans Hyperglot).
if [ "${INIT:-angelslim}" = e4b ]; then
  START=$(find /kaggle/input -type d -path "*e4b_vocab_mix_qwen3_4b/drafter" | head -n 1); VOCAB=--keep-vocab
  [ -n "$START" ] || { echo "=> Error : drafter E4b introuvable"; exit 1; }
else
  START=AngelSlim/Qwen3-4B_eagle3; VOCAB=
fi
python -m hyperglot.cli config --dir "$D" --target $TARGET --init "$START" $VOCAB \
  --devices cuda:0 cuda:1 --time-budget-h "$BUDGET_H" || exit 1
python -u -m hyperglot.cli train --dir "$D" 2>&1 | grep -E "=> |Error|Traceback" | tail -n 20

CUDA_VISIBLE_DEVICES=0 python -u -m hyperglot.cli eval --dir "$D" --drafters nouveau > "$W/log_byod_eval_0.txt" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m hyperglot.cli eval --dir "$D" --drafters depart > "$W/log_byod_eval_1.txt" 2>&1 &
wait
grep -h "=> " "$W"/log_byod_eval_*.txt | sed 's/^/=> eval : /'
