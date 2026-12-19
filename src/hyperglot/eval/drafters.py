"""Drafters utilisables par l'évaluateur.

Interface commune : `propose(ids, feats, k) -> list[int]` (au plus k ids du vocabulaire target).
- `ids`   : tous les tokens connus (prompt + générés), le dernier vient du target.
- `feats` : hidden states aux du target pour `ids[:-1]`, tenseur [len(ids)-1, 3H] (None si inutile).
"""

from __future__ import annotations

import torch

from hyperglot.model.eagle3_head import Eagle3Head


class Drafter:
    needs_features = False

    def propose(self, ids: list[int], feats: torch.Tensor | None, k: int) -> list[int]:
        raise NotImplementedError


class Eagle3Drafter(Drafter):
    """Draft en chaîne avec une tête EAGLE-3 (glouton). Recalcule toute la séquence à chaque pas : simple et exact."""

    needs_features = True

    def __init__(self, head: Eagle3Head, target_embedding: torch.nn.Module) -> None:
        self.head = head.eval()
        self.embedding = head.embed_tokens if head.embed_tokens is not None else target_embedding

    @torch.no_grad()
    def propose(self, ids: list[int], feats: torch.Tensor | None, k: int) -> list[int]:
        assert feats is not None and feats.shape[0] == len(ids) - 1, "feats doit couvrir ids[:-1]"
        dev = next(self.head.parameters()).device
        dtype = next(self.head.parameters()).dtype
        # Paire à la position i : (feature du target en i, embedding du token i+1).
        # La table d'embeddings du target peut être sur un autre GPU que la tête.
        emb_dev = next(self.embedding.parameters()).device
        emb = self.embedding(torch.tensor(ids[1:], device=emb_dev)).to(device=dev, dtype=dtype)
        hidden = self.head.fuse(feats.to(device=dev, dtype=dtype))
        out: list[int] = []
        for _ in range(k):
            positions = torch.arange(hidden.shape[0], device=dev)
            logits, h_out = self.head.step(emb[None], hidden[None], positions, last_only=True)
            draft_id = int(logits[0, -1].float().argmax())
            tok = int(self.head.draft_to_target(torch.tensor(draft_id, device=dev)))
            out.append(tok)
            next_emb = self.embedding(torch.tensor([tok], device=emb_dev)).to(device=dev, dtype=dtype)
            emb = torch.cat([emb, next_emb])
            hidden = torch.cat([hidden, h_out[0, -1:]])
        return out


class NgramDrafter(Drafter):
    """Baseline B2 : « prompt lookup ». Cherche la dernière occurrence des n derniers tokens et recopie la suite."""

    def __init__(self, max_n: int = 4, min_n: int = 1) -> None:
        self.max_n, self.min_n = max_n, min_n

    def propose(self, ids: list[int], feats: torch.Tensor | None, k: int) -> list[int]:
        for n in range(self.max_n, self.min_n - 1, -1):
            if len(ids) <= n:
                continue
            suffix = ids[-n:]
            # Recherche de la droite vers la gauche, sans compter le suffixe lui-même.
            for start in range(len(ids) - n - 1, -1, -1):
                if ids[start : start + n] == suffix:
                    cont = ids[start + n : start + n + k]
                    if cont:
                        return cont
        return []


class NoDrafter(Drafter):
    """Baseline B0 : aucun draft (τ = 1)."""

    def propose(self, ids: list[int], feats: torch.Tensor | None, k: int) -> list[int]:
        return []


class OracleDrafter(Drafter):
    """Pour les tests : propose la vraie suite gloutonne du target (τ doit valoir k+1)."""

    def __init__(self, target) -> None:
        self.target = target

    @torch.no_grad()
    def propose(self, ids: list[int], feats: torch.Tensor | None, k: int) -> list[int]:
        seq = list(ids)
        for _ in range(k):
            logits, _, _ = self._full(seq)
            seq.append(int(logits[-1].argmax()))
        return seq[len(ids):]

    def _full(self, seq: list[int]):
        use = self.target.use_cache
        self.target.use_cache = False
        try:
            return self.target.forward(seq)
        finally:
            self.target.use_cache = use


class ConstantDrafter(Drafter):
    """Pour les tests : propose toujours le même token (presque toujours rejeté)."""

    def __init__(self, token_id: int) -> None:
        self.token_id = token_id

    def propose(self, ids: list[int], feats: torch.Tensor | None, k: int) -> list[int]:
        return [self.token_id] * k
