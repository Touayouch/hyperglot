#!/usr/bin/env bash
# Kaggle (2 x T4) : faisabilité de Ministral-3-8B (cible entreprise), environ 1 h.
#   1. drafter public economize converti au format standard ;
#   2. vLLM : Ministral en fp16 sur 2 GPU (TP = 2), seul puis avec ce drafter (τ, tokens/s, FR et EN) ;
#   3. 64 réponses régénérées (sorties fp16 saines ?) ;
#   4. entraînement en ligne : quelques pas, drafter de largeur MLP 14 336 puis 6 144 (mémoire GPU relevée).
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé.
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
M=mistralai/Ministral-3-8B-Instruct-2512-BF16
R=$W/results/q0_ministral
mkdir -p "$R"

python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
  --out $W/drafters/economize_ministral || echo "=> Error : conversion"

S="$VPY scripts/vllm_speed.py --target $M --tp 2 --k 3 --n-per-lang 20 --langs fr en --out $R"
if [ -z "${SKIP_BASE:-}" ]; then
  $S --name ministral_base > $W/log_q0_base.txt 2>&1; grep -h "=> \|Error" $W/log_q0_base.txt | tail -n 6
fi
# Avec drafter (428M) : 0,85 de la mémoire ne laissait plus de place au cache KV (Q0 v1).
[ -z "${SKIP_ECO:-}" ] && $S --name ministral_economize --drafter $W/drafters/economize_ministral --gpu-mem 0.93 --max-model-len 3072   > $W/log_q0_eco.txt 2>&1
grep -h "=> \|Error" $W/log_q0_eco.txt | tail -n 6

python scripts/make_rag_demo.py --out $W/rag > /dev/null && \
  python -m hyperglot.cli prepare --prompts $W/rag/train.jsonl --n-test 0 --out $W/q0p > /dev/null
$VPY scripts/vllm_regenerate.py --inputs $W/q0p/train.jsonl --model $M --tp 2 --limit 64 --max-tokens 512 \
  --out $W/regen/ministral_q0 > $W/log_q0_regen.txt 2>&1; grep -h "=> \|Error" $W/log_q0_regen.txt | tail -n 3
python - <<'PY'
import json, glob
rows = [json.loads(l) for f in sorted(glob.glob("/kaggle/working/regen/ministral_q0/shard_*.jsonl")) for l in open(f)]
print("=> regen :", len(rows), "réponses ; finish :", {r["finish_reason"] for r in rows})
for r in rows[:2]:
    print("=> exemple :", r["response"][:300].replace("\n", " "))
PY

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for width in ${WIDTHS:-14336 6144}; do
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 10 > $W/mem_q0_$width.txt &
  SMI=$!
  python -u -m hyperglot.train.train_online --config configs/experiments/q0_ministral_train.yaml \
    --set drafter.intermediate_size=$width out_dir=$W/train/q0_ministral_$width > $W/log_q0_train_$width.txt 2>&1
  kill $SMI
  echo "=> train MLP $width : $(grep -h -E '^pas |=> fin|Error|OutOfMemory' $W/log_q0_train_$width.txt | tail -n 3 | tr '\n' ' ')"
  echo "=> mémoire max MLP $width (Mo) : GPU0 $(awk -F', ' '$1==0{gsub(/ MiB/,"",$2); if($2>m)m=$2} END{print m}' $W/mem_q0_$width.txt) / GPU1 $(awk -F', ' '$1==1{gsub(/ MiB/,"",$2); if($2>m)m=$2} END{print m}' $W/mem_q0_$width.txt)"
done
