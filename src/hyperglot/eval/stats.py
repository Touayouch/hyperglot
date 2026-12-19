"""Intervalles de confiance par bootstrap sur les prompts (README, section 8)."""

from __future__ import annotations

import numpy as np

from .acceptance import AcceptanceStats


def tau_from_prompts(per_prompt: list[AcceptanceStats]) -> float:
    """τ global = tokens produits / cycles, sur l'ensemble des prompts (pondéré par les cycles)."""
    cycles = sum(s.cycles for s in per_prompt)
    accepted = sum(sum(s.accepted_per_cycle) for s in per_prompt)
    return accepted / cycles + 1.0 if cycles else float("nan")


def bootstrap_tau(per_prompt: list[AcceptanceStats], n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
    """Rééchantillonne les prompts (pas les cycles), car les cycles d'un même prompt sont corrélés."""
    if not per_prompt:
        return {"tau": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_prompts": 0}
    acc = np.array([sum(s.accepted_per_cycle) for s in per_prompt], dtype=np.float64)
    cyc = np.array([s.cycles for s in per_prompt], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_prompt), size=(n_boot, len(per_prompt)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = acc[idx].sum(1) / cyc[idx].sum(1) + 1.0
    lo, hi = np.nanquantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"tau": tau_from_prompts(per_prompt), "ci_low": float(lo), "ci_high": float(hi), "n_prompts": len(per_prompt)}


def bootstrap_diff(a: list[AcceptanceStats], b: list[AcceptanceStats], n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
    """Différence τ(a) - τ(b) sur les MÊMES prompts (échantillons appariés, ex. deux drafters)."""
    assert len(a) == len(b), "comparaison appariée : mêmes prompts dans le même ordre"
    acc_a = np.array([sum(s.accepted_per_cycle) for s in a], dtype=np.float64)
    cyc_a = np.array([s.cycles for s in a], dtype=np.float64)
    acc_b = np.array([sum(s.accepted_per_cycle) for s in b], dtype=np.float64)
    cyc_b = np.array([s.cycles for s in b], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = acc_a[idx].sum(1) / cyc_a[idx].sum(1) - acc_b[idx].sum(1) / cyc_b[idx].sum(1)
    lo, hi = np.nanquantile(d, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"diff": tau_from_prompts(a) - tau_from_prompts(b), "ci_low": float(lo), "ci_high": float(hi)}
