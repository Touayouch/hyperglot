import numpy as np
import torch

from hyperglot.model.eagle3_head import Eagle3Config, Eagle3Head
from hyperglot.vocab.build_vocab import count_tokens, mix_weights, top_k_vocab, vocab_mask
from hyperglot.vocab.coverage import bootstrap_coverage, coverage, missing_tokens


def test_count_and_top_k():
    counts = count_tokens([[1, 1, 2], [3, 1], []], vocab_size=6)
    assert counts.tolist() == [0, 3, 1, 1, 0, 0]
    # 2 et 3 sont à égalité : le plus petit id gagne.
    assert top_k_vocab(counts, 2).tolist() == [1, 2]
    assert top_k_vocab(counts, 2, always_include=[5]).tolist() == [1, 5]


def test_mix_weights_normalizes_each_corpus():
    a = np.array([100, 0, 0])  # gros corpus
    b = np.array([0, 1, 1])    # petit corpus
    w = mix_weights(a, b, 0.5)
    assert np.isclose(w.sum(), 1.0) and np.isclose(w[0], 0.5) and np.isclose(w[1], 0.25)


def test_coverage_and_missing():
    counts = np.array([5, 3, 2, 0])
    mask = vocab_mask(np.array([0, 2]), 4)
    assert coverage(counts, mask) == 0.7
    assert missing_tokens(counts, mask) == [(1, 3)]
    per_doc = [np.array([0] * 5), np.array([1, 1, 1, 2, 2])]
    r = bootstrap_coverage(per_doc, mask, n_boot=200)
    assert r["coverage"] == 0.7 and r["ci_low"] <= 0.7 <= r["ci_high"]


def test_vocab_ids_plug_into_head():
    ids = top_k_vocab(np.array([0, 9, 0, 7, 5, 0, 3, 1]), 4)
    head = Eagle3Head(Eagle3Config(16, 32, 2, 1, vocab_size=8, draft_vocab_size=4))
    head.set_vocab_mapping(torch.from_numpy(ids))
    assert head.draft_to_target(torch.arange(4)).tolist() == ids.tolist()
