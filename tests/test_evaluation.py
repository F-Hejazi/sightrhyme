"""Tests for sightrhyme.evaluation: the odd-one-out mapping, ties, and bootstrap intervals."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sightrhyme import evaluation  # noqa: E402


def test_most_similar_pair_makes_the_third_image_odd():
    # Images 1 and 2 are identical, image 0 is different -> image 0 is the odd one out.
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    scores = evaluation.cosine_scores(emb, np.array([[0, 1, 2]]))
    assert scores.argmax(1)[0] == 0
    # Same with distances on scalar descriptors: values 5, 1, 1.2 -> image 0 is odd.
    scores = evaluation.distance_scores(np.array([5.0, 1.0, 1.2]), np.array([[0, 1, 2]]))
    assert scores.argmax(1)[0] == 0
    # Reordering the images moves the answer with them.
    scores = evaluation.cosine_scores(emb, np.array([[1, 0, 2]]))
    assert scores.argmax(1)[0] == 1


def test_agreement_uses_vote_shares_and_splits_ties():
    q = np.array([[0.6, 0.4, 0.0], [0.6, 0.4, 0.0]])
    scores = np.array([[0.9, 0.1, 0.0],   # picks image 0 -> 0.6
                       [0.5, 0.5, 0.0]])  # tie between 0 and 1 -> (0.6 + 0.4) / 2
    np.testing.assert_allclose(evaluation.agreement_per_item(scores, q), [0.6, 0.5])


def test_hard_accuracy_skips_human_ties():
    q = np.array([[0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.2, 0.2, 0.6]])
    scores = np.array([[0, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=float)
    hard = evaluation.hard_correct_per_item(scores, q)
    assert hard[0] == 1 and np.isnan(hard[1]) and hard[2] == 0


def test_random_scores_average_one_third():
    rng = np.random.default_rng(0)
    q = rng.dirichlet([1, 1, 1], size=20000)
    agree = evaluation.agreement_per_item(rng.random((20000, 3)), q)
    assert abs(agree.mean() - 1 / 3) < 0.01


def test_references():
    q = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    np.testing.assert_allclose(evaluation.human_reference_per_item(q), [1.0, 0.5])
    np.testing.assert_allclose(evaluation.oracle_per_item(q), [1.0, 0.5])


def test_bootstrap_intervals():
    values = np.random.default_rng(1).random(500)
    ci = evaluation.mean_ci(values, n_boot=2000)
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"] and ci["n"] == 500
    constant = evaluation.mean_ci(np.full(100, 0.4), n_boot=500)
    assert constant["ci_low"] == pytest.approx(0.4) and constant["ci_high"] == pytest.approx(0.4)
    with_nans = evaluation.mean_ci(np.array([1.0, np.nan, 0.0, 1.0]), n_boot=500)
    assert with_nans["n"] == 3 and with_nans["mean"] == pytest.approx(2 / 3)


def test_paired_difference_is_tighter_than_separate_intervals():
    rng = np.random.default_rng(2)
    difficulty = rng.random(1000)              # shared item difficulty dominates the scores
    a = difficulty + 0.02 + rng.normal(0, 0.01, 1000)
    b = difficulty + rng.normal(0, 0.01, 1000)
    paired = evaluation.paired_difference_ci(a, b, n_boot=2000)
    assert paired["excludes_zero"] and paired["mean"] == pytest.approx(0.02, abs=0.005)
    separate_a, separate_b = evaluation.mean_ci(a, n_boot=2000), evaluation.mean_ci(b, n_boot=2000)
    assert separate_a["ci_low"] < separate_b["ci_high"]  # separate intervals overlap
    with pytest.raises(ValueError):
        evaluation.paired_difference_ci(a, b[:10])


def test_clustered_ci_is_wider_when_items_share_a_triplet():
    rng = np.random.default_rng(3)
    triplet_effect = rng.normal(0, 1, 200)
    groups = np.repeat(np.arange(200), 5)                   # 5 items per triplet
    values = triplet_effect[groups] + rng.normal(0, 0.1, 1000)
    clustered = evaluation.clustered_mean_ci(values, groups, n_boot=2000)
    naive = evaluation.mean_ci(values, n_boot=2000)
    assert clustered["n_groups"] == 200 and clustered["n"] == 1000
    assert (clustered["ci_high"] - clustered["ci_low"]) > 1.5 * (naive["ci_high"] - naive["ci_low"])
    single = evaluation.clustered_mean_ci(values, np.arange(1000), n_boot=2000)
    assert abs((single["ci_high"] - single["ci_low"]) - (naive["ci_high"] - naive["ci_low"])) < 0.02
