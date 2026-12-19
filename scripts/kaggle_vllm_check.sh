#!/usr/bin/env bash
# Kaggle : installe vLLM dans un venv séparé (sans toucher au torch du notebook), puis mesure τ avec vLLM.
# Phase 0 : « vLLM s'installe-t-il et tourne-t-il sur T4 ? ». Phase 1 : comparaison avec l'évaluateur maison.
# On utilise `uv` : sur Kaggle, `python -m venv` échoue (pas d'ensurepip) — journal du 2026-11-19.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Hors de /kaggle/working (20 Go max, et tout ce qui y est est téléchargé avec les résultats).
ENV=/tmp/vllm_env
OUT="${HYPERGLOT_RESULTS:-/kaggle/working/results}/vllm_check"
mkdir -p "$OUT"

t0=$(date +%s)
pip install -q uv
rm -rf "$ENV"
uv venv -q "$ENV" --python "$(command -v python3)"
# --python explicite : sur Kaggle, `VIRTUAL_ENV=...` seul installe ailleurs (venv resté vide, run v5).
if ! uv pip install --python "$ENV/bin/python" vllm > "$OUT/install.log" 2>&1 \
   || ! "$ENV/bin/python" -c "import vllm" >> "$OUT/install.log" 2>&1; then
  echo "=> vLLM : ÉCHEC de l'installation (voir $OUT/install.log)"
  tail -n 30 "$OUT/install.log"
  exit 1
fi
echo "vLLM installé en $(( $(date +%s) - t0 )) s : $("$ENV/bin/python" -c 'import vllm; print(vllm.__version__)')"
# 1er argument facultatif : le script à lancer dans le venv (défaut : vllm_acceptance.py).
SCRIPT="$ROOT/scripts/vllm_acceptance.py"
if [[ "${1:-}" == *.py ]]; then SCRIPT="$ROOT/$1"; shift; fi
"$ENV/bin/python" -u "$SCRIPT" "$@"
