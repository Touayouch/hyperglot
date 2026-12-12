"""Tête EAGLE-3 en PyTorch pur (plan B du README, section 6.3).

Architecture (même convention que SpecForge / vLLM / SGLang) :

    f = fc( concat(h_bas, h_milieu, h_haut) )        # 3H -> H   (seulement au 1er pas)
    x = concat( input_layernorm(emb(token)), hidden_norm(f) )   # 2H
    f' = f + attn(x)  ;  f' = f' + mlp(post_attention_layernorm(f'))
    logits_draft = lm_head( norm(f') )                # sur le draft vocab
    token_target = token_draft + d2t[token_draft]

Aux pas suivants (TTT / inférence), f' remplace f (sans repasser par fc).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Eagle3Config:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int  # vocabulaire du target
    draft_vocab_size: int
    head_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    target_hidden_size: int | None = None  # si différent de hidden_size
    # Indices dans le tuple `hidden_states` de HF (0 = embeddings). None -> défaut (2, L//2, L-3).
    aux_hidden_state_layer_ids: list[int] | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.target_hidden_size is None:
            self.target_hidden_size = self.hidden_size

    @classmethod
    def from_dict(cls, d: dict) -> "Eagle3Config":
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: d[k] for k in known if k in d and d[k] is not None}
        # Les configs publiques nomment parfois les couches aux autrement.
        for alt in ("eagle_aux_hidden_state_layer_ids", "aux_hidden_state_layer_ids"):
            if d.get(alt) is not None:
                kwargs["aux_hidden_state_layer_ids"] = list(d[alt])
        if isinstance(d.get("eagle_config"), dict):
            ids = d["eagle_config"].get("eagle_aux_hidden_state_layer_ids")
            if ids is not None:
                kwargs["aux_hidden_state_layer_ids"] = list(ids)
        if "rope_theta" not in kwargs and isinstance(d.get("rope_parameters"), dict):
            kwargs["rope_theta"] = d["rope_parameters"].get("rope_theta", 1_000_000.0)
        kwargs["extra"] = {k: v for k, v in d.items() if k not in known}
        return cls(**kwargs)

    def to_dict(self) -> dict:
        d = dict(self.extra)
        d.update(
            {
                "architectures": ["LlamaForCausalLMEagle3"],
                "model_type": "llama",
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "num_hidden_layers": 1,
                "head_dim": self.head_dim,
                "vocab_size": self.vocab_size,
                "draft_vocab_size": self.draft_vocab_size,
                "rms_norm_eps": self.rms_norm_eps,
                "rope_theta": self.rope_theta,
                "max_position_embeddings": self.max_position_embeddings,
                "hidden_act": "silu",
                "tie_word_embeddings": False,
            }
        )
        if self.target_hidden_size != self.hidden_size:
            d["target_hidden_size"] = self.target_hidden_size
        if self.aux_hidden_state_layer_ids is not None:
            d["eagle_aux_hidden_state_layer_ids"] = list(self.aux_hidden_state_layer_ids)
        return d


def default_aux_layer_ids(num_target_layers: int) -> list[int]:
    """Indices dans `outputs.hidden_states` (HF) : entrée des couches 2, L//2 et L-3, comme vLLM / SpecForge."""
    return [2, num_target_layers // 2, num_target_layers - 3]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()  # en fp32 : évite les overflows fp16 (T4)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_inv_freq(head_dim: int, theta: float, scaling: dict | None = None) -> tuple[torch.Tensor, float]:
    """Fréquences RoPE et facteur d'attention. `scaling` = `rope_scaling` HF ; seul « yarn » est géré
    (Ministral 3 : un drafter qui reprend la table rotary du target doit utiliser la même), même formule que
    transformers / vLLM."""
    base = theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    rtype = (scaling or {}).get("rope_type", (scaling or {}).get("type", "default"))
    if rtype == "default":
        return 1.0 / base, 1.0
    if rtype != "yarn":
        raise NotImplementedError(f"rope_scaling {rtype!r} non géré")
    factor = float(scaling["factor"])
    orig = int(scaling.get("original_max_position_embeddings") or 4096)
    beta_fast, beta_slow = float(scaling.get("beta_fast") or 32), float(scaling.get("beta_slow") or 1)

    def get_mscale(scale: float, m: float = 1.0) -> float:
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    m, m_all = scaling.get("mscale"), scaling.get("mscale_all_dim")
    attn = get_mscale(factor, m) / get_mscale(factor, m_all) if m and m_all else \
        float(scaling.get("attention_factor") or get_mscale(factor))

    def corr_dim(n_rot: float) -> float:
        return (head_dim * math.log(orig / (n_rot * 2 * math.pi))) / (2 * math.log(theta))

    low, high = corr_dim(beta_fast), corr_dim(beta_slow)
    if scaling.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, head_dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(head_dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    extrapolation = 1 - ramp  # 1 : fréquence d'origine (hautes fréquences), 0 : interpolée par `factor`
    inv_freq = (1.0 / (factor * base)) * (1 - extrapolation) + (1.0 / base) * extrapolation
    return inv_freq, attn


def _rope(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype,
          scaling: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq, attn = rope_inv_freq(head_dim, theta, scaling)
    freqs = positions.float()[:, None] * inv_freq.to(positions.device)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * attn).to(dtype), (emb.sin() * attn).to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


TTT_CHUNK = 512


def _recompute(fn, *args):
    """Appelle fn ; pendant l'entraînement, ses activations sont recalculées au backward au lieu d'être gardées."""
    if not torch.is_grad_enabled():
        return fn(*args)
    from torch.utils.checkpoint import checkpoint

    return checkpoint(fn, *args, use_reentrant=False)


def _ttt_rows(q: torch.Tensor, k0: torch.Tensor, v0: torch.Tensor, start: int,
              chain_k: list[torch.Tensor], chain_v: list[torch.Tensor]) -> torch.Tensor:
    """Attention TTT des lignes start..start+n-1 : clés du pas 0 (causal, positions < start+n) + diagonales."""
    n, m, scale = q.shape[2], k0.shape[2], 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k0.transpose(-1, -2)) * scale
    causal = torch.ones(n, m, dtype=torch.bool, device=q.device).tril(diagonal=start)
    scores = scores.masked_fill(~causal, float("-inf"))
    diag = [((q * kr).sum(-1, keepdim=True) * scale) for kr in chain_k]
    probs = torch.softmax(torch.cat([scores, *diag], dim=-1).float(), dim=-1).to(q.dtype)
    out = probs[..., :m] @ v0
    for r, vr in enumerate(chain_v):
        out = out + probs[..., m + r : m + r + 1] * vr
    return out


class Eagle3Attention(nn.Module):
    def __init__(self, cfg: Eagle3Config) -> None:
        super().__init__()
        self.cfg = cfg
        h, hd = cfg.hidden_size, cfg.head_dim
        self.q_proj = nn.Linear(2 * h, cfg.num_attention_heads * hd, bias=False)
        self.k_proj = nn.Linear(2 * h, cfg.num_key_value_heads * hd, bias=False)
        self.v_proj = nn.Linear(2 * h, cfg.num_key_value_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * hd, h, bias=False)

    def qkv(self, x: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """q [B, h, T, d], k et v [B, h, T, d] (têtes KV déjà répétées), RoPE appliqué aux positions données."""
        b, t, _ = x.shape
        cfg = self.cfg
        q = self.q_proj(x).view(b, t, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        cos, sin = _rope(positions, cfg.head_dim, cfg.rope_theta, q.dtype, cfg.extra.get("rope_scaling"))
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        rep = cfg.num_attention_heads // cfg.num_key_value_heads
        return q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = self.qkv(x, positions)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(self.cfg.head_dim))
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))

    def forward_ttt(self, q: torch.Tensor, k0: torch.Tensor, v0: torch.Tensor,
                    chain_k: list[torch.Tensor], chain_v: list[torch.Tensor]) -> torch.Tensor:
        """Attention du pas TTT s ≥ 1, pour toutes les chaînes i à la fois.

        La chaîne i (contexte = paires 0..i) voit : les clés du pas 0 aux positions j ≤ i (causal), puis ses
        propres clés des pas 1..s (une seule par pas : la « diagonale »). C'est exactement ce que voit
        l'inférence quand elle ajoute des positions au bout du contexte (voir Eagle3Drafter).
        """
        b, h, t, d = q.shape
        # Par blocs de lignes, avec recalcul au backward : les scores [B, h, T, T] ne sont jamais gardés en entier
        # (manque de mémoire sur T4 avec T = 2 048 et 32 têtes : Q0c Ministral).
        outs = []
        for a in range(0, t, TTT_CHUNK):
            c = min(a + TTT_CHUNK, t)
            args = (q[:, :, a:c], k0[:, :, :c], v0[:, :, :c], a,
                    [k[:, :, a:c] for k in chain_k], [v[:, :, a:c] for v in chain_v])
            outs.append(_recompute(_ttt_rows, *args))
        return self.o_proj(torch.cat(outs, dim=2).transpose(1, 2).reshape(b, t, -1))


class Eagle3MLP(nn.Module):
    def __init__(self, cfg: Eagle3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DecoderLayer(nn.Module):
    def __init__(self, cfg: Eagle3Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Eagle3Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = Eagle3MLP(cfg)

    def forward(self, input_emb: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        residual = hidden
        x = torch.cat((self.input_layernorm(input_emb), self.hidden_norm(hidden)), dim=-1)
        hidden = residual + self.self_attn(x, positions)
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class Eagle3Head(nn.Module):
    """Tête EAGLE-3. Les embeddings de tokens sont ceux du target (passés en argument) sauf si le checkpoint en contient."""

    def __init__(self, cfg: Eagle3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(3 * cfg.target_hidden_size, cfg.hidden_size, bias=False)
        self.midlayer = Eagle3DecoderLayer(cfg)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.draft_vocab_size, bias=False)
        self.embed_tokens: nn.Embedding | None = None
        # d2t : décalage draft -> target (target_id = draft_id + d2t[draft_id]). t2d : masque bool sur le vocab target.
        self.register_buffer("d2t", torch.zeros(cfg.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(cfg.vocab_size, dtype=torch.bool))

    def set_vocab_mapping(self, draft_to_target_ids: torch.Tensor) -> None:
        """`draft_to_target_ids[i]` = id target du token draft i (strictement croissant de préférence)."""
        ids = draft_to_target_ids.long().to(self.d2t.device)
        assert ids.numel() == self.cfg.draft_vocab_size
        self.d2t.copy_(ids - torch.arange(ids.numel(), device=ids.device))
        self.t2d.zero_()
        self.t2d[ids] = True

    def draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids + self.d2t[draft_ids]

    def fuse(self, aux_hidden: torch.Tensor) -> torch.Tensor:
        """aux_hidden : [..., 3*H_target] -> [..., H]."""
        return self.fc(aux_hidden)

    def step(
        self, input_emb: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, last_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Un passage dans la couche. Renvoie (logits draft vocab, hidden de sortie pré-norm).

        `last_only` : logits seulement pour la dernière position (inférence ; évite T x 32k inutiles).
        """
        out = self.midlayer(input_emb, hidden, positions)
        h = out[:, -1:] if last_only else out
        return self.lm_head(self.norm(h)), out

    def ttt_forward(self, tok_emb: torch.Tensor, aux: torch.Tensor, steps: int) -> list[torch.Tensor]:
        """Training-Time Test : `steps` pas de draft déroulés pour toutes les positions à la fois.

        tok_emb : [B, T, H] embeddings des tokens x_0..x_{T-1} ; aux : [B, T, 3H] features du target.
        Renvoie une liste de `steps` logits [B, T, V_draft]. Au pas s, la chaîne i (contexte = paires 0..i)
        reçoit le token x_{i+1+s} (forçage par la vraie suite) et prédit x_{i+2+s}.
        Les positions dont le token d'entrée dépasse la séquence reçoivent un embedding nul (à masquer
        dans la perte).
        """
        b, t, _ = tok_emb.shape
        layer = self.midlayer
        attn = layer.self_attn
        pos = torch.arange(t, device=tok_emb.device)

        def shifted(n: int) -> torch.Tensor:  # e[:, i] = tok_emb[:, i + n]
            out = torch.zeros_like(tok_emb)
            if n < t:
                out[:, : t - n] = tok_emb[:, n:]
            return out

        def finish(hidden_in: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
            h = hidden_in + attn_out
            return h + _recompute(lambda y: layer.mlp(layer.post_attention_layernorm(y)), h)

        hidden = self.fc(aux)
        logits: list[torch.Tensor] = []
        k0 = v0 = None
        chain_k: list[torch.Tensor] = []
        chain_v: list[torch.Tensor] = []
        for s in range(steps):
            x = torch.cat((layer.input_layernorm(shifted(1 + s)), layer.hidden_norm(hidden)), dim=-1)
            q, k, v = attn.qkv(x, pos + s)
            if s == 0:
                k0, v0 = k, v
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(attn.cfg.head_dim))
                a = attn.o_proj(a.transpose(1, 2).reshape(b, t, -1))
            else:
                chain_k.append(k)
                chain_v.append(v)
                a = attn.forward_ttt(q, k0, v0, chain_k, chain_v)
            hidden = finish(hidden, a)
            logits.append(self.lm_head(self.norm(hidden)))
        return logits
