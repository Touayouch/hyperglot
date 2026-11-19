#!/usr/bin/env bash
# Envoie un dossier local de données comme dataset Kaggle PRIVÉ (création ou nouvelle version).
#   scripts/kaggle_upload_data.sh data/prompts eagle-fr-prompts "prompts v1"
set -euo pipefail
SRC="$1"; SLUG="$2"; MSG="${3:-maj}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KAGGLE="$ROOT/.venv/bin/kaggle"
USER_NAME="$("$KAGGLE" config view 2>/dev/null | awk -F': ' '/username/ {print $2}')"
ID="$USER_NAME/$SLUG"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
cp -r "$SRC"/. "$WORK"/
cat > "$WORK/dataset-metadata.json" <<EOF
{"title": "$SLUG", "id": "$ID", "licenses": [{"name": "other"}]}
EOF
if "$KAGGLE" datasets status "$ID" >/dev/null 2>&1; then
  "$KAGGLE" datasets version -p "$WORK" -m "$MSG" -q
else
  "$KAGGLE" datasets create -p "$WORK" -q   # privé par défaut
fi
for _ in $(seq 1 30); do
  st="$("$KAGGLE" datasets status "$ID" 2>/dev/null || true)"; [ "$st" = "ready" ] && break; sleep 10
done
echo "Dataset $ID : ${st:-inconnu}"
