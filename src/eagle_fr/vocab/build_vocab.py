"""Construction d'un vocabulaire de draft (README, section 6.5).

Méthode standard : le draft vocab = les N tokens les plus fréquents dans les réponses.
- V-EN / V-FR : comptes sur un seul corpus.
- V-MIX : mélange pondéré des fréquences RELATIVES (chaque langue normalisée à 1), poids `w_fr`.
Le résultat est une liste d'ids target triée (croissante), directement utilisable par
`Eagle3Head.set_vocab_mapping` (tables d2t / t2d).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def count_tokens(token_lists: Iterable[list[int]], vocab_size: int) -> np.ndarray:
    counts = np.zeros(vocab_size, dtype=np.int64)
    for ids in token_lists:
        if len(ids):
            counts += np.bincount(np.asarray(ids, dtype=np.int64), minlength=vocab_size)[:vocab_size]
    return counts


def top_k_vocab(weights: np.ndarray, k: int, always_include: Iterable[int] = ()) -> np.ndarray:
    """Les k ids de plus grand poids (+ ids forcés, ex. <|im_end|>), triés par id croissant.

    À poids égal, l'id le plus petit gagne (résultat déterministe).
    """
    forced = sorted(set(int(i) for i in always_include))
    if len(forced) > k:
        raise ValueError("trop d'ids forcés")
    w = weights.astype(np.float64).copy()
    w[forced] = -np.inf  # déjà pris
    order = np.lexsort((np.arange(len(w)), -w))  # poids décroissant, puis id croissant
    chosen = [i for i in order[: k - len(forced)]]
    return np.sort(np.array(forced + chosen, dtype=np.int64))


def mix_weights(counts_a: np.ndarray, counts_b: np.ndarray, w_b: float) -> np.ndarray:
    """(1 - w_b) * freq_a + w_b * freq_b, chaque corpus normalisé à une somme de 1."""
    fa = counts_a / max(counts_a.sum(), 1)
    fb = counts_b / max(counts_b.sum(), 1)
    return (1.0 - w_b) * fa + w_b * fb


def vocab_mask(ids: np.ndarray, vocab_size: int) -> np.ndarray:
    m = np.zeros(vocab_size, dtype=bool)
    m[ids] = True
    return m
