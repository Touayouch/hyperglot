"""Couverture d'un draft vocab (expérience E1) : part des occurrences de tokens qui sont DANS le vocabulaire.

Un token hors du draft vocab ne peut jamais être proposé : la couverture est donc une borne
supérieure de l'acceptation « token par token » (α_1 ≤ couverture, en ordre de grandeur).
"""

from __future__ import annotations

import numpy as np


def coverage(counts: np.ndarray, mask: np.ndarray) -> float:
    total = counts.sum()
    return float(counts[mask].sum() / total) if total else float("nan")


def bootstrap_coverage(per_doc_ids: list[np.ndarray], mask: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """IC par bootstrap sur les documents (réponses), pas sur les tokens. `per_doc_ids` : ids de chaque document."""
    docs = [d for d in per_doc_ids if len(d)]
    inside = np.array([mask[d].sum() for d in docs], dtype=np.float64)
    total = np.array([len(d) for d in docs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
    boots = inside[idx].sum(1) / total[idx].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"coverage": float(inside.sum() / total.sum()), "ci_low": float(lo), "ci_high": float(hi)}


def missing_tokens(counts: np.ndarray, mask: np.ndarray, top: int = 30) -> list[tuple[int, int]]:
    """Les tokens les plus fréquents du corpus qui sont HORS du vocabulaire : [(id, nombre), ...]."""
    c = counts.copy()
    c[mask] = 0
    order = np.argsort(-c)[:top]
    return [(int(i), int(c[i])) for i in order if c[i] > 0]
