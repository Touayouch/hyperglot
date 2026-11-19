"""Évaluateur maison (README, section 6.4) : décodage spéculatif glouton, draft en chaîne.

Pour chaque cycle : le drafter propose k tokens, le target les vérifie en une passe, on garde
le plus long préfixe égal à l'argmax du target, puis le target ajoute 1 token (correction ou bonus).

Métriques :
- τ (acceptance length) = moyenne de (tokens acceptés + 1) par cycle.
- α_i (non conditionnel) = fraction des cycles où la position i est acceptée (convention vLLM / Quickscale).
- α_i conditionnel = acceptés en i / cycles où la position i a été atteinte.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .drafters import Drafter
from .target import Target


@dataclass
class AcceptanceStats:
    k: int
    accepted_per_cycle: list[int] = field(default_factory=list)  # n acceptés par cycle (0..k)
    proposed_per_cycle: list[int] = field(default_factory=list)  # longueur du draft (≤ k)

    def add(self, n_accepted: int, n_proposed: int) -> None:
        self.accepted_per_cycle.append(n_accepted)
        self.proposed_per_cycle.append(n_proposed)

    def merge(self, other: "AcceptanceStats") -> None:
        self.accepted_per_cycle += other.accepted_per_cycle
        self.proposed_per_cycle += other.proposed_per_cycle

    @property
    def cycles(self) -> int:
        return len(self.accepted_per_cycle)

    @property
    def tau(self) -> float:
        return (sum(self.accepted_per_cycle) / self.cycles + 1.0) if self.cycles else float("nan")

    def alpha(self) -> list[float]:
        c = self.cycles
        return [sum(n > i for n in self.accepted_per_cycle) / c if c else float("nan") for i in range(self.k)]

    def alpha_conditional(self) -> list[float]:
        res = []
        for i in range(self.k):
            reached = sum(n >= i and p > i for n, p in zip(self.accepted_per_cycle, self.proposed_per_cycle))
            acc = sum(n > i for n in self.accepted_per_cycle)
            res.append(acc / reached if reached else float("nan"))
        return res

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "cycles": self.cycles,
            "tau": self.tau,
            "alpha": self.alpha(),
            "alpha_conditional": self.alpha_conditional(),
        }


@dataclass
class GenerationResult:
    tokens: list[int]  # tokens générés (sans le prompt)
    stats: AcceptanceStats


def _truncate(new: list[int], eos_ids: set[int]) -> tuple[list[int], bool]:
    for j, t in enumerate(new):
        if t in eos_ids:
            return new[: j + 1], True
    return new, False


@torch.no_grad()
def greedy_generate(
    target: Target,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: set[int] | None = None,
    return_margins: bool = False,
):
    """Génération normale du target (référence pour le test de non-régression).

    Avec `return_margins`, renvoie aussi l'écart de logits top-1 − top-2 à chaque pas
    (un petit écart = quasi-égalité, sensible aux erreurs d'arrondi fp16).
    """
    eos_ids = eos_ids or set()
    ids = list(prompt_ids)
    logits, _, cache = target.forward(ids)
    out: list[int] = []
    margins: list[float] = []
    while True:
        top2 = logits[-1].topk(2)
        tok = int(top2.indices[0])
        out.append(tok)
        margins.append(float(top2.values[0] - top2.values[1]))
        ids.append(tok)
        if tok in eos_ids or len(out) >= max_new_tokens:
            return (out, margins) if return_margins else out
        logits, _, cache = target.forward([tok] if target.use_cache else ids, cache)


@torch.no_grad()
def speculative_generate(
    target: Target,
    drafter: Drafter,
    prompt_ids: list[int],
    k: int,
    max_new_tokens: int,
    eos_ids: set[int] | None = None,
) -> GenerationResult:
    eos_ids = eos_ids or set()
    stats = AcceptanceStats(k=k)
    ids = list(prompt_ids)
    n_prompt = len(ids)

    # Préremplissage : le target lit le prompt et produit le 1er token (pas compté comme un cycle).
    logits, aux, cache = target.forward(ids)
    feats = aux if drafter.needs_features else None  # couvre ids[:-1] après l'ajout ci-dessous
    first = int(logits[-1].argmax())
    ids.append(first)
    done = first in eos_ids

    while not done and len(ids) - n_prompt < max_new_tokens:
        draft = drafter.propose(ids, feats, k)[:k]
        if target.use_cache:
            logits, aux, cache = target.forward([ids[-1]] + draft, cache)
        else:
            logits, aux, _ = target.forward(ids + draft)
            logits, aux = logits[len(ids) - 1 :], aux[len(ids) - 1 :]
        preds = logits.argmax(-1).tolist()  # k+1 prédictions : positions de draft[0..k-1] puis bonus

        n = 0
        while n < len(draft) and draft[n] == preds[n]:
            n += 1
        stats.add(n, len(draft))
        new = draft[:n] + [preds[n]]

        if feats is not None:
            feats = torch.cat([feats, aux[: n + 1]])
        if target.use_cache:
            Target.crop(cache, len(ids) + n)
        new, done = _truncate(new, eos_ids)
        ids += new

    return GenerationResult(tokens=ids[n_prompt:][:max_new_tokens], stats=stats)
