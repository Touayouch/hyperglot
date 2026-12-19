"""Tests de l'évaluateur : la sortie spéculative doit être IDENTIQUE à la génération normale."""

import pytest
import torch

from hyperglot.eval.acceptance import AcceptanceStats, greedy_generate, speculative_generate
from hyperglot.eval.drafters import ConstantDrafter, Eagle3Drafter, NgramDrafter, NoDrafter, OracleDrafter
from hyperglot.eval.target import Target
from hyperglot.model.eagle3_head import Eagle3Config, Eagle3Head

MAX_NEW = 40


def make_head(model, seed: int = 0) -> Eagle3Head:
    torch.manual_seed(seed)
    c = model.config
    head = Eagle3Head(
        Eagle3Config(
            hidden_size=c.hidden_size,
            intermediate_size=c.intermediate_size,
            num_attention_heads=c.num_attention_heads,
            num_key_value_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            vocab_size=c.vocab_size,
            draft_vocab_size=64,
        )
    )
    head.set_vocab_mapping(torch.arange(0, c.vocab_size, 2))  # un token sur deux
    return head.eval()


def test_greedy_matches_hf_generate(tiny_model, prompts):
    target = Target(tiny_model)
    for p in prompts:
        ours = greedy_generate(target, p, MAX_NEW)
        hf = tiny_model.generate(
            torch.tensor([p]), max_new_tokens=MAX_NEW, min_new_tokens=MAX_NEW, do_sample=False, eos_token_id=None, pad_token_id=0
        )[0, len(p):].tolist()
        assert ours == hf


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("kind", ["none", "constant", "ngram", "oracle", "eagle3"])
def test_speculative_is_lossless(tiny_model, prompts, use_cache, k, kind):
    target = Target(tiny_model, use_cache=use_cache)
    drafter = {
        "none": lambda: NoDrafter(),
        "constant": lambda: ConstantDrafter(7),
        "ngram": lambda: NgramDrafter(),
        "oracle": lambda: OracleDrafter(target),
        "eagle3": lambda: Eagle3Drafter(make_head(tiny_model), target.model.get_input_embeddings()),
    }[kind]()
    for p in prompts:
        ref = greedy_generate(target, p, MAX_NEW)
        res = speculative_generate(target, drafter, p, k=k, max_new_tokens=MAX_NEW)
        assert res.tokens == ref, f"sortie différente ({kind}, k={k}, cache={use_cache})"
        assert 1.0 <= res.stats.tau <= k + 1


def test_fp32_lm_head_same_outputs_in_fp32(prompts):
    """En fp32, la LM head « fp32 » ne doit rien changer (même modèle, mêmes sorties)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, tie_word_embeddings=False)
    m = Qwen3ForCausalLM(cfg).eval()
    ref = greedy_generate(Target(m), prompts[1], 20)
    out = greedy_generate(Target(m, fp32_lm_head=True), prompts[1], 20)
    assert out == ref


def test_oracle_accepts_everything(tiny_model, prompts):
    target = Target(tiny_model)
    k = 3
    res = speculative_generate(target, OracleDrafter(target), prompts[1], k=k, max_new_tokens=MAX_NEW)
    assert all(n == k for n in res.stats.accepted_per_cycle)
    assert res.stats.tau == k + 1
    assert res.stats.alpha() == [1.0] * k


def test_no_drafter_tau_is_one(tiny_model, prompts):
    res = speculative_generate(Target(tiny_model), NoDrafter(), prompts[0], k=3, max_new_tokens=10)
    assert res.stats.tau == 1.0
    assert res.stats.cycles == 9  # 1 token au préremplissage + 9 cycles d'1 token


def test_cache_and_nocache_give_same_stats(tiny_model, prompts):
    for p in prompts:
        stats = []
        for use_cache in (True, False):
            target = Target(tiny_model, use_cache=use_cache)
            drafter = Eagle3Drafter(make_head(tiny_model), target.model.get_input_embeddings())
            stats.append(speculative_generate(target, drafter, p, k=3, max_new_tokens=MAX_NEW).stats.accepted_per_cycle)
        assert stats[0] == stats[1]


def test_eos_stops_generation(tiny_model, prompts):
    target = Target(tiny_model)
    ref = greedy_generate(target, prompts[2], MAX_NEW)
    eos = ref[10]
    expected = ref[: ref.index(eos) + 1]
    assert greedy_generate(target, prompts[2], MAX_NEW, eos_ids={eos}) == expected
    res = speculative_generate(target, OracleDrafter(target), prompts[2], k=5, max_new_tokens=MAX_NEW, eos_ids={eos})
    assert res.tokens == expected


def test_alpha_definitions():
    s = AcceptanceStats(k=3)
    for n in (3, 1, 0, 2):
        s.add(n, 3)
    assert s.tau == pytest.approx(1 + 6 / 4)
    assert s.alpha() == pytest.approx([3 / 4, 2 / 4, 1 / 4])
    assert s.alpha_conditional() == pytest.approx([3 / 4, 2 / 3, 1 / 2])
