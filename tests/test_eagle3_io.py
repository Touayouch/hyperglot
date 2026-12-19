import json

import torch
from safetensors.torch import load_file, save_file

from hyperglot.eval.acceptance import speculative_generate
from hyperglot.eval.drafters import Eagle3Drafter
from hyperglot.eval.target import Target
from hyperglot.model.io import load_eagle3, save_eagle3
from test_acceptance import make_head


def test_vocab_mapping():
    head = make_head_simple()
    ids = torch.tensor([0, 5, 9, 20])
    head.set_vocab_mapping(ids)
    assert head.draft_to_target(torch.arange(4)).tolist() == ids.tolist()
    assert head.t2d.sum() == 4 and head.t2d[ids].all()


def make_head_simple():
    from hyperglot.model.eagle3_head import Eagle3Config, Eagle3Head

    return Eagle3Head(Eagle3Config(32, 64, 4, 2, vocab_size=30, draft_vocab_size=4))


def test_save_load_roundtrip(tiny_model, prompts, tmp_path):
    head = make_head(tiny_model)
    save_eagle3(head, tmp_path, dtype=torch.float32)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["draft_vocab_size"] == 64 and cfg["num_hidden_layers"] == 1
    keys = set(load_file(str(tmp_path / "model.safetensors")))
    assert {"fc.weight", "d2t", "t2d", "lm_head.weight", "midlayer.self_attn.q_proj.weight"} <= keys

    loaded = load_eagle3(tmp_path)
    target = Target(tiny_model)
    emb = tiny_model.get_input_embeddings()
    a = speculative_generate(target, Eagle3Drafter(head, emb), prompts[2], k=3, max_new_tokens=30)
    b = speculative_generate(target, Eagle3Drafter(loaded, emb), prompts[2], k=3, max_new_tokens=30)
    assert a.stats.accepted_per_cycle == b.stats.accepted_per_cycle


def test_load_alternative_prefix(tiny_model, tmp_path):
    """Certains outils nomment la couche `layers.0.*` au lieu de `midlayer.*`."""
    head = make_head(tiny_model)
    save_eagle3(head, tmp_path, dtype=torch.float32)
    state = load_file(str(tmp_path / "model.safetensors"))
    state = {k.replace("midlayer.", "layers.0."): v for k, v in state.items()}
    del state["t2d"]  # doit être reconstruit depuis d2t
    save_file(state, str(tmp_path / "model.safetensors"))
    loaded = load_eagle3(tmp_path)
    assert torch.equal(loaded.t2d, head.t2d)
    assert torch.equal(loaded.midlayer.self_attn.q_proj.weight, head.midlayer.self_attn.q_proj.weight)


def test_split_revision():
    from hyperglot.model.io import split_revision

    assert split_revision("Hassan-touayouch/hyperglot@qwen3-4b") == ("Hassan-touayouch/hyperglot", "qwen3-4b")
    assert split_revision("AngelSlim/Qwen3-4B_eagle3") == ("AngelSlim/Qwen3-4B_eagle3", None)
    assert split_revision("Hassan-touayouch/hyperglot@qwen3-4b", "main") == ("Hassan-touayouch/hyperglot@qwen3-4b", "main")
