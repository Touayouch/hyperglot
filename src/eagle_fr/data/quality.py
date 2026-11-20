"""Contrôles qualité simples des réponses régénérées (partagés par le QC et le chargement d'entraînement)."""

from __future__ import annotations

import re

FR_WORDS = set("le la les des une est et que qui dans pour pas sur avec ce cette sont vous nous il elle au aux du "
               "en par plus mais ou être fait peut comme".split())
EN_WORDS = set("the and is are of to in that for with this it on be as you your can by an or from at not "
               "which have will was".split())


def guess_lang(text: str) -> str:
    """'fr', 'en' ou '?' (trop peu de mots-outils), d'après les 400 premiers mots."""
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", text.lower())[:400]
    fr = sum(w in FR_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    if fr + en < 5:
        return "?"
    return "fr" if fr > en else "en"


def has_loop(ids: list[int], n: int = 20, min_repeats: int = 4) -> bool:
    """Vrai si le même bloc de n tokens se répète au moins `min_repeats` fois à la fin (boucle de génération)."""
    if len(ids) < n * min_repeats:
        return False
    tail = ids[-n * min_repeats:]
    block = tail[-n:]
    return all(tail[i * n:(i + 1) * n] == block for i in range(min_repeats))
