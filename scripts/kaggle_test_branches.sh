#!/usr/bin/env bash
# Kaggle (2 x T4) : chaque branche du dépôt public Hassan-touayouch/hyperglot se charge-t-elle dans vLLM ?
# Petit test (10 questions par langue, batch 1), sans jeton : le dépôt doit être public.
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé. Argument : ministral (2 GPU), qwen (GPU 0) ou de (GPU 1).
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
S="$VPY scripts/vllm_speed.py --drafter Hassan-touayouch/hyperglot --n-per-lang 10 --batch-sizes 1 --out /kaggle/working/results/test_branches"
run() { local n=$1; shift; $S --name "$n" "$@" > /kaggle/working/log_test_$n.txt 2>&1; echo "=> $n : $(grep -h "=> \|Error" /kaggle/working/log_test_$n.txt | tail -n 3 | tr '\n' ' ')"; }
case "${1:-}" in
  ministral) run branch_ministral --revision ministral-3-8b --target mistralai/Ministral-3-8B-Instruct-2512-BF16 --tp 2 \
               --gpu-mem 0.93 --max-model-len 3072 --langs fr en ;;
  qwen) run branch_qwen3_4b --revision qwen3-4b --langs fr en ;;
  de) run branch_qwen3_4b_de --revision qwen3-4b-de --langs de en ;;
esac
