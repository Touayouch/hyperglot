#!/usr/bin/env bash
# Kaggle (2 x T4) : Q0b Ministral-3-8B, environ 1 h.
#   1. prompts v1 ; régénération du shard 0 (1 000 prompts FR) du futur run (mêmes entrées, mêmes limites) ;
#   2. notre évaluateur sur le drafter economize converti (validation de la RoPE yarn) ;
#   3. entraînement depuis economize, MLP gelé : mémoire et vitesse sur des exemples réels.
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé.
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
M=mistralai/Ministral-3-8B-Instruct-2512-BF16
uv pip install -q --python "$VPY" pyyaml || true

python scripts/build_prompts.py --config configs/data/prompts_v1.yaml --out data/prompts > $W/log_q0b_prompts.txt 2>&1 \
  || { tail -n 5 $W/log_q0b_prompts.txt; exit 1; }
# Futur run : 16 500 FR + 6 000 EN, 23 shards de 1 000 ; ici seulement le shard 0 (nparts 23).
$VPY scripts/vllm_regenerate.py --inputs data/prompts/fr_v1.jsonl data/prompts/en_v1.jsonl --limits 16500 6000 \
  --model $M --tp 2 --part 0 --nparts 23 --out $W/regen/ministral_fr_en > $W/log_q0b_regen.txt 2>&1
grep -h "=> \|Error" $W/log_q0b_regen.txt | tail -n 3

# Après vLLM seulement : cette option casse l'all-reduce de vLLM entre les 2 GPU.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
  --out $W/drafters/economize_ministral || exit 1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5 > $W/mem_q0b_eval.txt &
SMI=$!
HYPERGLOT_RESULTS=$W/results python -u -m hyperglot.eval.run_eval --config configs/experiments/q0b_ministral_eval.yaml \
  > $W/log_q0b_eval.txt 2>&1
kill $SMI
grep -h "^=> \|Error" $W/log_q0b_eval.txt | tail -n 4

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5 > $W/mem_q0b_train.txt &
SMI=$!
python -u -m hyperglot.train.train_online --config configs/experiments/q0b_ministral_train.yaml > $W/log_q0b_train.txt 2>&1
kill $SMI
echo "=> train : $(grep -h -E '^pas |=> fin|Error' $W/log_q0b_train.txt | tail -n 3 | tr '\n' ' ')"
for f in eval train; do
  echo "=> mémoire max $f (Mo) : GPU0 $(awk -F', ' '$1==0{gsub(/ MiB/,"",$2); if($2+0>m)m=$2+0} END{print m}' $W/mem_q0b_$f.txt) / GPU1 $(awk -F', ' '$1==1{gsub(/ MiB/,"",$2); if($2+0>m)m=$2+0} END{print m}' $W/mem_q0b_$f.txt)"
done
