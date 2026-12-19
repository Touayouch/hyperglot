#!/usr/bin/env bash
# Kaggle (2 x T4) : suite de kaggle_compare_qwen3_4b.sh pour les deux drafters qui n'avaient pas démarré.
#   - DeepSeek EAGLE-3 (ttt7) : architecture "Qwen3Eagle3Model" inconnue de vLLM 0.35. Copie locale avec le nom
#     de la classe vLLM équivalente (Eagle3Qwen3ForCausalLM) et ses 5 couches auxiliaires ; poids inchangés.
#   - DFlash (z-lab, 5 couches) : plus assez de mémoire pour le cache KV à 0,85 ; 0,93 et contexte 2 048.
# Prérequis : scripts/kaggle_vllm_setup.sh déjà lancé. Argument 0 ou 1 : un drafter par GPU.
set -uo pipefail
VPY=/tmp/vllm_env/bin/python
W=/kaggle/working
S="$VPY scripts/vllm_speed.py --n-per-lang 40 --out $W/results/compare_qwen3_4b"
run() { local n=$1; shift; $S --name "$n" "$@" > $W/log_cmp_$n.txt 2>&1; echo "=> $n : $(grep -h "=> \|Error" $W/log_cmp_$n.txt | tail -n 4 | tr '\n' ' ')"; }
if [ "${1:-0}" = 0 ]; then
  D=$W/drafters/deepseek_eagle3
  $VPY - "$D" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
src = Path(snapshot_download("deepseek-ai/eagle3_qwen3_4b_ttt7"))
dst = Path(sys.argv[1]); dst.mkdir(parents=True, exist_ok=True)
(dst / "model.safetensors").symlink_to(src / "model.safetensors")
c = json.loads((src / "config.json").read_text())
c["architectures"] = ["Eagle3Qwen3ForCausalLM"]
c["eagle_aux_hidden_state_layer_ids"] = c["target_layer_ids"]
c["draft_vocab_size"] = c["vocab_size"]
(dst / "config.json").write_text(json.dumps(c, indent=2))
print("=> DeepSeek EAGLE-3 préparé :", c["architectures"], c["eagle_aux_hidden_state_layer_ids"])
PY
  run deepseek_eagle3_k3 --drafter $D --k 3
  run deepseek_eagle3_k7 --drafter $D --k 7
else
  run dflash_zlab --drafter z-lab/Qwen3-4B-DFlash-b16 --method dflash --k 15 --gpu-mem 0.93 --max-model-len 2048
fi
