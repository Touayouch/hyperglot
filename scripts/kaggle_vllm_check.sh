#!/usr/bin/env bash
# Kaggle : installe vLLM dans un venv séparé (sans toucher au torch du notebook), puis mesure τ avec vLLM.
# Phase 0 : « vLLM s'installe-t-il et tourne-t-il sur T4 ? ». Phase 1 : comparaison avec l'évaluateur maison.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV=/kaggle/working/vllm_env
OUT="${EAGLE_FR_RESULTS:-/kaggle/working/results}/vllm_check"
mkdir -p "$OUT"

t0=$(date +%s)
python -m venv "$ENV"
"$ENV/bin/pip" install -q --upgrade pip
if ! "$ENV/bin/pip" install -q vllm > "$OUT/install.log" 2>&1; then
  echo "=> vLLM : ÉCHEC de l'installation (voir $OUT/install.log)"
  tail -n 30 "$OUT/install.log"
  exit 1
fi
echo "vLLM installé en $(( $(date +%s) - t0 )) s : $("$ENV/bin/python" -c 'import vllm; print(vllm.__version__)')"
"$ENV/bin/python" -u "$ROOT/scripts/vllm_acceptance.py" "$@"
