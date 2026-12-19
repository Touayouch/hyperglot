#!/usr/bin/env bash
# Envoie le code (dataset privé) et lance le notebook d'évaluation sur Kaggle (GPU T4 x2, privé).
#
#   scripts/kaggle_push.sh                       # jobs par défaut (validation B1 + E0)
#   scripts/kaggle_push.sh --limit 3             # petit run de test : 3 prompts par jeu
#   scripts/kaggle_push.sh --gpu0 configs/a.yaml --gpu1 configs/b.yaml   # jobs au choix
# (les options sont celles de scripts/make_kaggle_notebook.py)
#
# Prérequis : jeton Kaggle dans ~/.kaggle (jamais dans le dépôt), CLI `kaggle` dans le venv.
# Suivi :     kaggle kernels status <user>/eagle-fr-eval
# Résultats : kaggle kernels output <user>/eagle-fr-eval -p results/kaggle/<dossier>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KAGGLE="$ROOT/.venv/bin/kaggle"
USER_NAME="${KAGGLE_USER:-$("$KAGGLE" config view 2>/dev/null | awk -F': ' '/username/ {print $2}')}"
USER_NAME="${USER_NAME:-hassantouayouch}"
# Nom du dataset de code, modifiable avec CODE_DATASET=...
DS_SLUG="${CODE_DATASET:-hyperglot-src}"
DS_ID="$USER_NAME/$DS_SLUG"
# KERNEL=eagle-fr-train scripts/kaggle_push.sh ...  : notebook séparé (chaque version REMPLACE la sortie
# de la précédente : ne pas écraser un notebook dont la sortie sert de données, ex. eagle-fr-eval v10 = régénération).
KERNEL_SLUG="${KERNEL:-eagle-fr-eval}"
KERNEL_ID="$USER_NAME/$KERNEL_SLUG"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cd "$ROOT"
# Quota GPU restant (un run qui épuise le quota est coupé et Kaggle jette sa sortie).
"$KAGGLE" quota 2>/dev/null | grep -E 'resource|GPU' || true
if [ -n "$(git status --porcelain)" ]; then
  echo "Attention : modifications non commitées (seul le dernier commit est envoyé)." >&2
fi
COMMIT="$(git rev-parse --short HEAD)"

# 1) Code -> dataset privé (contenu du dernier commit uniquement : pas de secrets, pas de .venv).
#    Sans results/ (plusieurs dizaines de Mo de sorties d'évaluation, inutiles sur Kaggle ; upload très lent).
mkdir -p "$WORK/ds"
git archive --format=tar --prefix=hyperglot/ HEAD -- . ':(exclude)results' | tar -x -C "$WORK/ds"
cat > "$WORK/ds/dataset-metadata.json" <<EOF
{"title": "$DS_SLUG", "id": "$DS_ID", "licenses": [{"name": "apache-2.0"}]}
EOF
if "$KAGGLE" datasets status "$DS_ID" >/dev/null 2>&1; then
  "$KAGGLE" datasets version -p "$WORK/ds" -m "commit $COMMIT" -r zip -q
else
  "$KAGGLE" datasets create -p "$WORK/ds" -r zip -q   # privé par défaut
fi
echo "Dataset $DS_ID à jour (commit $COMMIT). Attente du traitement par Kaggle..."
for _ in $(seq 1 30); do
  st="$("$KAGGLE" datasets status "$DS_ID" 2>/dev/null || true)"
  [ "$st" = "ready" ] && break
  sleep 10
done
echo "Statut dataset : ${st:-inconnu}"

# Datasets Kaggle supplémentaires (ex. prompts) : EXTRA_DATASETS="user/a user/b" scripts/kaggle_push.sh ...
DS_SOURCES="[\"$DS_ID\""
for d in ${EXTRA_DATASETS:-}; do DS_SOURCES="$DS_SOURCES, \"$d\""; done
DS_SOURCES="$DS_SOURCES]"
# Sorties d'autres notebooks en entrée (ex. données régénérées) : EXTRA_KERNELS="user/eagle-fr-eval"
KS_LIST=""
for k in ${EXTRA_KERNELS:-}; do KS_LIST="${KS_LIST:+$KS_LIST, }\"$k\""; done
KS_SOURCES="[$KS_LIST]"

# 2) Notebook -> kernel privé, GPU T4 x2, Internet activé.
mkdir -p "$WORK/kernel"
# Canal de suivi en direct (ntfy.sh) : nom secret stocké HORS du dépôt, injecté dans le notebook privé.
NTFY_FILE="$HOME/.config/hyperglot/ntfy_topic"
[ -s "$NTFY_FILE" ] && export HYPERGLOT_NTFY_TOPIC="$(cat "$NTFY_FILE")"
"$ROOT/.venv/bin/python" "$ROOT/scripts/make_kaggle_notebook.py" "$WORK/kernel/kaggle_eval.ipynb" "$@"
cat > "$WORK/kernel/kernel-metadata.json" <<EOF
{
  "id": "$KERNEL_ID",
  "title": "$KERNEL_SLUG",
  "code_file": "kaggle_eval.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": $( [ "${ACCEL:-}" = none ] && echo false || echo true ),
  "enable_internet": true,
  "dataset_sources": $DS_SOURCES,
  "competition_sources": [],
  "kernel_sources": $KS_SOURCES
}
EOF
# ACCEL=none : notebook sans GPU (ex. envoi vers Hugging Face), ne consomme pas de quota GPU.
if [ "${ACCEL:-}" = none ]; then
  "$KAGGLE" kernels push -p "$WORK/kernel"
else
  "$KAGGLE" kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4
fi
echo "Lancé : $KERNEL_ID (options : ${*:-défaut}, commit $COMMIT)"
