"""Contrôles qualité simples des réponses régénérées (partagés par le QC et le chargement d'entraînement)."""

from __future__ import annotations

import re

FR_WORDS = set("le la les des une est et que qui dans pour pas sur avec ce cette sont vous nous il elle au aux du "
               "en par plus mais ou être fait peut comme".split())
EN_WORDS = set("the and is are of to in that for with this it on be as you your can by an or from at not "
               "which have will was".split())
DE_WORDS = set("der die das und ist nicht ein eine einen zu mit sich auf für von den dem des im es wird werden "
               "sind auch oder wie bei kann diese sie wir ich".split())
_WORDS = {"fr": FR_WORDS, "en": EN_WORDS, "de": DE_WORDS}


def known_langs() -> tuple[str, ...]:
    """Langues que `guess_lang` sait reconnaître."""
    return tuple(_WORDS)


def guess_lang(text: str, langs: tuple[str, ...] = ("fr", "en")) -> str:
    """Langue la plus probable parmi `langs`, ou '?' (trop peu de mots-outils), d'après les 400 premiers mots.

    Par défaut FR/EN seulement : le résultat est alors identique à la version d'origine (filtres des runs FR/EN).
    """
    pattern = r"[a-zàâçéèêëîïôûùüÿœ']+" if "de" not in langs else r"[a-zàâçéèêëîïôûùüÿœäöß']+"
    words = re.findall(pattern, text.lower())[:400]
    counts = {lang: sum(w in _WORDS[lang] for w in words) for lang in langs}
    if sum(counts.values()) < 5:
        return "?"
    if langs == ("fr", "en"):
        return "fr" if counts["fr"] > counts["en"] else "en"
    return max(langs, key=lambda lang: counts[lang])


def has_loop(ids: list[int], n: int = 20, min_repeats: int = 4) -> bool:
    """Vrai si le même bloc de n tokens se répète au moins `min_repeats` fois à la fin (boucle de génération)."""
    if len(ids) < n * min_repeats:
        return False
    tail = ids[-n * min_repeats:]
    block = tail[-n:]
    return all(tail[i * n:(i + 1) * n] == block for i in range(min_repeats))
