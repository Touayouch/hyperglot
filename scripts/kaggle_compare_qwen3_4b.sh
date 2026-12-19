#!/usr/bin/env bash
# Kaggle (2 x T4) : vitesse vLLM de Qwen3-4B avec les drafters publics récents (DeepSeek, DFlash) et le nôtre (E4b).
# Même protocole que eagle-fr-speed : MT-Bench 1er tour, 40 FR + 40 EN, batch 1 et 8, fp16, greedy.
# Chaque drafter est mesuré avec son nombre de tokens prévu (EAGLE-3 : k = 3 comme avant, plus k = 7 pour DeepSeek ttt7 ;
# DFlash : bloc - 1 ; DSpark : taille du bloc).
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé. Entrée (EXTRA_KERNELS) : eagle-fr-train-e4b.
# Argument 0 ou 1 : moitié des mesures (une par GPU, lancées avec --gpu0 / --gpu1 ; Qwen3-4B tient sur un T4).
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
S="$VPY scripts/vllm_speed.py --n-per-lang 40 --out $W/results/compare_qwen3_4b"
run() { local n=$1; shift; $S --name "$n" "$@" > $W/log_cmp_$n.txt 2>&1; echo "=> $n : $(grep -h "=> \|Error" $W/log_cmp_$n.txt | tail -n 4 | tr '\n' ' ')"; }
if [ "${1:-0}" = 0 ]; then
  run base
  run angelslim --drafter AngelSlim/Qwen3-4B_eagle3 --k 3
  run whiflash --drafter WhiFlash/Qwen3-4B-EAGLE3 --k 3
  run e4b --drafter train/e4b_vocab_mix_qwen3_4b/drafter --k 3
else
  run deepseek_eagle3_k3 --drafter deepseek-ai/eagle3_qwen3_4b_ttt7 --k 3
  run deepseek_eagle3_k7 --drafter deepseek-ai/eagle3_qwen3_4b_ttt7 --k 7
  run dflash_zlab --drafter z-lab/Qwen3-4B-DFlash-b16 --method dflash --k 15
  run dspark_deepseek --drafter deepseek-ai/dflash_qwen3_4b_block7 --method dspark --k 7
fi
