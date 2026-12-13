"""Tests for sightrhyme.heads: logit ordering, loss, and that training learns a planted signal."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sightrhyme import data, evaluation, heads  # noqa: E402


def test_logits_follow_the_same_convention_as_evaluation():
    torch.manual_seed(0)
    head = heads.ProjectionHead(8).eval()
    feats = torch.randn(10, 8)
    rows = np.array([[0, 1, 2], [3, 4, 5], [9, 2, 7]])
    with torch.no_grad():
        logits = heads.head_scores(head, feats, rows)
        emb = head.embed(feats).numpy()
    expected = evaluation.cosine_scores(emb, rows) / float(head.log_tau.detach().exp())
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-5)


def test_soft_cross_entropy_is_minimal_at_the_target():
    q = torch.tensor([[0.7, 0.2, 0.1]])
    at_target = heads.soft_cross_entropy(torch.log(q), q)
    elsewhere = heads.soft_cross_entropy(torch.log(torch.tensor([[0.1, 0.2, 0.7]])), q)
    assert at_target < elsewhere


def make_items(rng, features, n):
    """Triplets whose odd image is shifted along dimension 0; humans agree 80/10/10."""
    rows, q = [], []
    for _ in range(n):
        idx = rng.choice(len(features), 3, replace=False)
        odd = rng.integers(3)
        features[idx[odd], 0] += 3.0
        rows.append(idx)
        shares = np.full(3, 0.1)
        shares[odd] = 0.8
        q.append(shares)
    return data.ItemSet("x", "a", [], np.array(rows), np.array(q))


def test_training_learns_a_planted_signal():
    rng = np.random.default_rng(0)
    feats = rng.standard_normal((3000, 16)).astype(np.float32)
    train, val = make_items(rng, feats, 600), make_items(rng, feats, 200)
    features = torch.as_tensor(feats)
    head, info = heads.train_head(features, [train], [val], heads.TrainConfig(max_epochs=15, seed=0))
    agreement = evaluation.agreement_per_item(heads.head_scores(head, features, val.rows), val.q).mean()
    assert agreement > 0.6  # chance is 1/3, the ceiling is 0.8
    assert info["best_epoch"] >= 1 and info["parameters"] == 16 * 256 + 256 + 256 * 128 + 128 + 1
