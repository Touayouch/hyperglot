#!/usr/bin/env bash
# Lit le canal de suivi en direct (ntfy.sh) des notebooks Kaggle.
#   scripts/ntfy_watch.sh            # flux continu (nouveaux messages), reconnexion automatique
#   scripts/ntfy_watch.sh poll 30m   # messages des 30 dernières minutes, puis sortie
# Le nom du canal est secret et stocké hors du dépôt : ~/.config/hyperglot/ntfy_topic
set -uo pipefail
T="$(cat "$HOME/.config/hyperglot/ntfy_topic")"
if [ "${1:-}" = "poll" ]; then
  curl -sL -m 20 "https://ntfy.sh/$T/raw?poll=1&since=${2:-30m}"
  exit 0
fi
since="${2:-1m}"
while true; do
  # Flux JSON ; on n'affiche que le texte des messages. `since` évite de perdre ce qui arrive pendant une reconnexion.
  curl -sNL "https://ntfy.sh/$T/json?since=$since" 2>/dev/null \
    | python3 -u -c '
import json, sys
for line in sys.stdin:
    try:
        d = json.loads(line)
    except ValueError:
        continue
    if d.get("event") == "message":
        print(d.get("message", ""), flush=True)'
  since="2m"
  sleep 5
done
