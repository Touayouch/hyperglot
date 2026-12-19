from hyperglot.eval.acceptance import AcceptanceStats
from hyperglot.eval.stats import bootstrap_diff, bootstrap_tau


def _stats(accepted):
    s = AcceptanceStats(k=3)
    for n in accepted:
        s.add(n, 3)
    return s


def test_bootstrap_tau_contains_point_estimate():
    per_prompt = [_stats([3, 2, 1]), _stats([0, 0, 1]), _stats([2, 2, 2, 3]), _stats([1, 1])]
    r = bootstrap_tau(per_prompt, n_boot=500)
    assert r["ci_low"] <= r["tau"] <= r["ci_high"]
    assert r["tau"] == 1 + 18 / 12


def test_bootstrap_diff_zero_for_same_drafter():
    per_prompt = [_stats([3, 2, 1]), _stats([0, 0, 1])]
    r = bootstrap_diff(per_prompt, per_prompt, n_boot=200)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
