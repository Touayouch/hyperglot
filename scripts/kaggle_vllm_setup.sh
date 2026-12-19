#!/usr/bin/env bash
# Kaggle : installe vLLM dans /tmp/vllm_env (venv uv séparé). Idempotent : ne fait rien si vLLM est déjà là.
# À lancer UNE fois (job --both) avant des jobs vLLM en parallèle sur les 2 GPU.
set -uo pipefail
ENV=/tmp/vllm_env
OUT="${HYPERGLOT_RESULTS:-/kaggle/working/results}/vllm_setup"
mkdir -p "$OUT"
if [ -x "$ENV/bin/python" ] && "$ENV/bin/python" -c "import vllm" 2>/dev/null; then
  echo "vLLM déjà installé"; exit 0
fi
t0=$(date +%s)
pip install -q uv
rm -rf "$ENV"
uv venv -q "$ENV" --python "$(command -v python3)"
if ! uv pip install --python "$ENV/bin/python" vllm > "$OUT/install.log" 2>&1 \
   || ! "$ENV/bin/python" -c "import vllm" >> "$OUT/install.log" 2>&1; then
  echo "=> vLLM : ÉCHEC de l'installation (voir $OUT/install.log)"; tail -n 30 "$OUT/install.log"; exit 1
fi
echo "=> vLLM installé en $(( $(date +%s) - t0 )) s : $("$ENV/bin/python" -c 'import vllm; print(vllm.__version__)')"
