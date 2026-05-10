import numpy as np
import pytest

from powm import ScoringWeights, compute_composite_scores
from powm.leader import WeightedLeaderSelector
from powm.reputation import ReputationTracker


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        ScoringWeights(alpha=0.5, beta=0.5, gamma=0.5, delta=0.5)


def test_composite_scores_sum_to_one():
    w = compute_composite_scores(
        stakes=[100, 200, 300],
        reputations=[0.0, 1.0, -1.0],
        uptimes=[0.9, 0.95, 0.99],
        latencies_ms=[30, 60, 120],
    )
    assert np.isclose(w.sum(), 1.0)
    assert (w >= 0).all()


def test_min_stake_drops_small_validators():
    w = compute_composite_scores(
        stakes=[5, 5, 5000],
        reputations=[0.0, 0.0, 0.0],
        uptimes=[1.0, 1.0, 1.0],
        latencies_ms=[50, 50, 50],
        min_stake=100.0,
    )
    # dua validator pertama seharusnya 0
    assert w[0] == 0 and w[1] == 0
    assert w[2] == 1.0


def test_reputation_decay():
    rep = ReputationTracker()
    rep.on_valid_block("a")
    first = rep.get("a")
    for _ in range(200):
        rep.on_valid_block("a")
    # Convergence target = reward_valid karena (1-lambda) bobot baru
    assert rep.get("a") > first
    assert rep.get("a") <= rep.params.reward_valid + 1e-6


def test_leader_selector_distribution():
    sel = WeightedLeaderSelector(seed=b"t")
    ids = ["a", "b", "c"]
    weights = np.array([0.7, 0.2, 0.1])
    counts = {i: 0 for i in ids}
    for r in range(20000):
        counts[sel.select(ids, weights, r)] += 1
    total = sum(counts.values())
    emp = np.array([counts[i] / total for i in ids])
    assert np.allclose(emp, weights, atol=0.02)
