#!/usr/bin/env bash
# Attend la fin du notebook Kaggle, puis télécharge sa sortie.
#   scripts/kaggle_wait.sh [dossier_de_sortie] [kernel_id]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KAGGLE="$ROOT/.venv/bin/kaggle"
OUT="${1:-$ROOT/results/kaggle/$(date +%Y%m%d_%H%M)}"
KERNEL_ID="${2:-hassantouayouch/eagle-fr-eval}"

while true; do
  status="$("$KAGGLE" kernels status "$KERNEL_ID" 2>&1 | tail -n 1)"
  echo "$(date +%H:%M) $status"
  # Seul le statut Kaggle compte : une coupure réseau (ConnectionError...) ne doit pas arrêter l'attente.
  case "$status" in
    *KernelWorkerStatus.COMPLETE*|*KernelWorkerStatus.ERROR*|*KernelWorkerStatus.CANCEL*) break ;;
  esac
  sleep 60
done
mkdir -p "$OUT"
"$KAGGLE" kernels output "$KERNEL_ID" -p "$OUT" -o -q 2>&1 | tail -n 3
echo "Sortie téléchargée dans $OUT"
ls -la "$OUT"
