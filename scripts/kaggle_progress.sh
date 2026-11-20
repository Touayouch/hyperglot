#!/usr/bin/env bash
# Suivi continu d'un notebook Kaggle EN COURS : n'affiche que les NOUVELLES lignes de progression
# (« => ... », préfixées [gpuX]) et les changements de statut ; s'arrête quand le run est terminé.
#   scripts/kaggle_progress.sh eagle-fr-regen-fr1 [intervalle_s]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KAGGLE="$ROOT/.venv/bin/kaggle"
SLUG="$1"; INTERVAL="${2:-120}"
USER_NAME="$("$KAGGLE" config view 2>/dev/null | awk -F': ' '/username/ {print $2}')"
ID="$USER_NAME/$SLUG"
SEEN="$(mktemp)"; trap 'rm -f "$SEEN"' EXIT
last_status=""
while true; do
  st="$("$KAGGLE" kernels status "$ID" 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*' | tail -n 1)"
  if [ -n "$st" ] && [ "$st" != "$last_status" ]; then
    echo "$(date +%H:%M) statut : ${st#KernelWorkerStatus.}"
    last_status="$st"
  fi
  # Logs du run en cours : on garde les lignes de progression et d'erreur, sans doublons.
  "$KAGGLE" kernels logs "$ID" 2>/dev/null \
    | sed 's/\\n/\n/g' \
    | grep -E '\[gpu[0-9]*\]|Traceback|Error|OutOfMemory' \
    | sed -E 's/^.*(\[gpu[0-9]*\])/\1/; s/".*$//' \
    | while IFS= read -r line; do
        if ! grep -qxF "$line" "$SEEN"; then echo "$line" >> "$SEEN"; echo "$(date +%H:%M) $line"; fi
      done
  case "$st" in
    *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date +%H:%M) FIN du run : ${st#KernelWorkerStatus.}"; exit 0 ;;
  esac
  sleep "$INTERVAL"
done
