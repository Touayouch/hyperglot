"""Enveloppe du target (gelé) : logits + hidden states des 3 couches EAGLE-3, avec KV cache recadrable."""

from __future__ import annotations

import torch

from eagle_fr.model.eagle3_head import default_aux_layer_ids


class Target:
    def __init__(self, model, aux_layer_ids: list[int] | None = None, use_cache: bool = True) -> None:
        self.model = model.eval()
        self.use_cache = use_cache
        n_layers = model.config.num_hidden_layers
        self.aux_layer_ids = list(aux_layer_ids) if aux_layer_ids is not None else default_aux_layer_ids(n_layers)
        if max(self.aux_layer_ids) > n_layers:
            raise ValueError(f"aux_layer_ids {self.aux_layer_ids} hors limites ({n_layers} couches)")

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(ids)

    @torch.no_grad()
    def forward(self, input_ids: list[int], cache=None) -> tuple[torch.Tensor, torch.Tensor, object]:
        """Renvoie (logits [T, V] en fp32, aux [T, 3H], cache).

        Avec `use_cache`, `input_ids` ne contient que les nouveaux tokens (le cache couvre le début).
        """
        x = torch.tensor([input_ids], device=self.device)
        out = self.model(
            input_ids=x,
            past_key_values=cache,
            use_cache=self.use_cache,
            output_hidden_states=True,
        )
        aux = torch.cat([out.hidden_states[i][0] for i in self.aux_layer_ids], dim=-1)
        return out.logits[0].float(), aux, (out.past_key_values if self.use_cache else None)

    @staticmethod
    def crop(cache, length: int) -> None:
        """Garde les `length` premiers tokens du cache.

        transformers 5 refuse une longueur positive ; un nombre négatif (« retirer n tokens »)
        est accepté par la v4 et la v5.
        """
        if cache is None:
            return
        extra = cache.get_seq_length() - length
        if extra > 0:
            cache.crop(-extra)
        assert cache.get_seq_length() == length
