"""Conversion d'un drafter economize vers le format EAGLE-3 standard."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "convert_economize", Path(__file__).resolve().parents[1] / "scripts" / "convert_economize.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)


def test_convert_state_names():
    z = torch.zeros(1)
    state = {f"eagle3.{k}": z for k in ("fc.weight", "norm.weight", "lm_head.weight", "d2t", "t2d",
                                         "layer.self_attn.q_proj.weight", "layer.hidden_norm.weight")}
    out = ce.convert_state(state)
    assert set(out) == {"fc.weight", "norm.weight", "lm_head.weight", "d2t", "t2d",
                        "midlayer.self_attn.q_proj.weight", "midlayer.hidden_norm.weight"}
    with pytest.raises(KeyError):
        ce.convert_state({"autre.poids": z})


def test_config_copies_target_yarn_rope():
    eco = {"techniques": [{"technique": "eagle3", "config": {"intermediate_size": 14336, "rope_theta": None}}]}
    target = {"text_config": {"hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32,
                              "num_key_value_heads": 8, "head_dim": 128, "num_hidden_layers": 34, "vocab_size": 131072,
                              "rms_norm_eps": 1e-5, "max_position_embeddings": 262144,
                              "rope_parameters": {"rope_type": "yarn", "factor": 16.0, "rope_theta": 1e6,
                                                  "original_max_position_embeddings": 16384,
                                                  "llama_4_scaling_beta": 0.1}}}
    cfg = ce.make_config(eco, target, 32768)
    assert cfg["eagle_aux_hidden_state_layer_ids"] == [2, 17, 31] and cfg["rope_theta"] == 1e6
    assert cfg["rope_scaling"]["rope_type"] == "yarn" and "llama_4_scaling_beta" not in cfg["rope_scaling"]
    assert cfg["draft_vocab_size"] == 32768 and cfg["num_key_value_heads"] == 8
