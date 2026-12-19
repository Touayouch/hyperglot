"""Entraînement de bout en bout sur CPU avec un tout petit target : la perte baisse, la reprise marche,
l'export se recharge et s'utilise à l'inférence sans changer la sortie."""

import json

import pytest
import torch

from hyperglot.eval.acceptance import greedy_generate, speculative_generate
from hyperglot.eval.drafters import Eagle3Drafter
from hyperglot.eval.target import Target
from hyperglot.model.io import load_eagle3
from hyperglot.train.train_online import train


@pytest.fixture(scope="module")
def setup(tmp_path_factory, tiny_model):
    root = tmp_path_factory.mktemp("train")
    tiny_model.save_pretrained(root / "target")
    target = Target(tiny_model)
    g = torch.Generator().manual_seed(3)
    regen = root / "regen"
    regen.mkdir()
    with (regen / "shard_00000.jsonl").open("w") as f:
        for k in range(40):
            prompt = torch.randint(0, 128, (int(torch.randint(4, 9, (1,), generator=g)),), generator=g).tolist()
            resp = greedy_generate(target, prompt, 24)  # vraies sorties greedy du target, comme la phase 3
            f.write(json.dumps({"id": f"x{k}", "lang": "fr" if k % 2 else "en", "prompt_token_ids": prompt,
                                "response_token_ids": resp}) + "\n")
    return root


def make_cfg(root, out, **train_over):
    tr = {"epochs": 4, "lr": 3e-3, "warmup_steps": 2, "grad_accum": 4, "ttt_steps": 3, "step_decay": 0.8,
          "ckpt_minutes": 0, "eval_every": 0, "log_every": 1, "fp16": False}
    tr.update(train_over)
    return {"name": "test", "seed": 0, "out_dir": str(out),
            "target": {"model_id": str(root / "target"), "dtype": "float32", "device": "cpu"},
            "drafter": {"init": "scratch", "draft_vocab_size": 64, "intermediate_size": 64, "vocab_mix_fr": 0.5,
                        "device": "cpu"},
            "data": {"regen": [str(root / "regen")], "n_fr": 16, "n_en": 16, "val_per_lang": 4, "max_len": 64,
                     "filters": {"wrong_lang": False, "loops": False}},  # tokens aléatoires du mini-modèle
            "train": tr}


def test_loss_decreases_and_export_works(setup, tiny_model):
    out = setup / "run1"
    summary = train(make_cfg(setup, out))
    assert summary["finished"]
    logs = [json.loads(l) for l in (out / "metrics.jsonl").open() if '"loss"' in l]
    first, last = logs[0]["loss"][0], logs[-1]["loss"][0]
    assert last < first, f"la perte n'a pas baissé : {first} -> {last}"

    head = load_eagle3(out / "drafter")
    target = Target(tiny_model)
    drafter = Eagle3Drafter(head, tiny_model.get_input_embeddings())
    prompt = [5, 9, 2, 77, 3]
    ref = greedy_generate(target, prompt, 30)
    res = speculative_generate(target, drafter, prompt, k=3, max_new_tokens=30)
    assert res.tokens == ref  # le drafter entraîné ne change jamais la sortie
    assert res.stats.tau > 1.0  # et il accepte des tokens (données = sorties du target)


def test_resume_after_cut(setup):
    out = setup / "run2"
    s1 = train(make_cfg(setup, out, max_steps=5))
    assert not s1["finished"] and s1["opt_steps"] == 5
    # Arrêt avant la fin : checkpoint pour la reprise ET export partiel (pour l'évaluation qui suit).
    assert (out / "ckpt" / "latest.pt").exists() and (out / "drafter").exists()
    s2 = train(make_cfg(setup, out))  # reprend au pas 5
    assert s2["finished"] and s2["opt_steps"] == s2["total_steps"]


def test_rebuild_vocab_from_public_drafter(setup, tiny_model):
    """E4 : on part d'un drafter existant (ici celui de run1) et on remplace son vocab ; les tokens communs gardent
    leurs lignes de lm_head, la couche entraînée est conservée, et l'entraînement repart sans erreur."""
    from hyperglot.train.train_online import build_head

    src = setup / "run1" / "drafter"
    if not src.exists():
        train(make_cfg(setup, setup / "run1"))
    old = load_eagle3(src)
    old_ids = old.draft_to_target(torch.arange(old.cfg.draft_vocab_size)).tolist()
    cfg = make_cfg(setup, setup / "run3")
    cfg["drafter"] = {"init": str(src), "vocab": "rebuild", "vocab_mix_fr": 1.0, "device": "cpu",
                      "vocab_sources": [str(setup / "regen")]}
    head, info = build_head(cfg, tiny_model, [], [2, 4, 5], [0], val={})
    new_ids = head.draft_to_target(torch.arange(head.cfg.draft_vocab_size)).tolist()
    assert new_ids == sorted(new_ids) and 0 in new_ids and head.t2d.sum() == len(new_ids)
    assert info["tokens_communs_avec_ancien_vocab"] > 0
    for j, t in enumerate(new_ids):  # lignes conservées pour les tokens communs
        if t in old_ids:
            assert torch.allclose(head.lm_head.weight[j], old.lm_head.weight[old_ids.index(t)])
    assert torch.allclose(head.fc.weight, old.fc.weight)  # couche entraînée conservée
    s = train({**cfg, "train": {**cfg["train"], "max_steps": 3}})
    assert s["opt_steps"] == 3 and (setup / "run3" / "drafter").exists()


def test_freeze_keeps_frozen_weights(setup):
    """drafter.freeze : les paramètres gelés ne bougent pas, les autres s'entraînent ; l'export contient tout."""
    src = setup / "run1" / "drafter"
    if not src.exists():
        train(make_cfg(setup, setup / "run1"))
    old = load_eagle3(src)
    cfg = make_cfg(setup, setup / "run_freeze", max_steps=3)
    cfg["drafter"] = {"init": str(src), "device": "cpu", "freeze": ["midlayer.mlp"]}
    s = train(cfg)
    new = load_eagle3(setup / "run_freeze" / "drafter")
    assert s["init"]["geles"]["parametres"] == sum(p.numel() for p in old.midlayer.mlp.parameters())
    for (n, a), b in zip(old.midlayer.mlp.state_dict().items(), new.midlayer.mlp.state_dict().values()):
        assert torch.allclose(a.float(), b.float(), atol=1e-2), n  # export bf16
    assert not torch.allclose(old.fc.weight.float(), new.fc.weight.float())


def test_soft_ce_chunks_match_direct_computation():
    import torch
    import torch.nn.functional as F

    from hyperglot.train.train_online import soft_ce

    torch.manual_seed(0)
    logits = torch.randn(70, 50, requires_grad=True)
    target = torch.randn(70, 50)
    direct = -(F.softmax(target, -1) * F.log_softmax(logits, -1)).sum(-1)
    (g_direct,) = torch.autograd.grad(direct.sum(), logits)
    chunked = soft_ce(logits, target, chunk=16)
    (g_chunked,) = torch.autograd.grad(chunked.sum(), logits)
    assert torch.allclose(direct, chunked, atol=1e-6)
    assert torch.allclose(g_direct, g_chunked, atol=1e-6)
