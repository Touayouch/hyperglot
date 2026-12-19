"""RoPE yarn du drafter (Ministral 3) : identique à transformers."""

import torch

from hyperglot.model.eagle3_head import rope_inv_freq

YARN = {"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 16384, "beta_fast": 32.0,
        "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "rope_theta": 1e6}


def test_yarn_matches_transformers():
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    cfg = LlamaConfig(hidden_size=4096, num_attention_heads=32, head_dim=128, max_position_embeddings=262144,
                      rope_parameters=dict(YARN))
    ref, ref_attn = ROPE_INIT_FUNCTIONS["yarn"](cfg, "cpu")
    inv, attn = rope_inv_freq(128, 1e6, YARN)
    assert torch.allclose(inv, ref.float(), rtol=1e-5) and abs(attn - ref_attn) < 1e-6


def test_default_rope_unchanged():
    inv, attn = rope_inv_freq(8, 10000.0, None)
    assert attn == 1.0 and torch.allclose(inv, 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8)))
