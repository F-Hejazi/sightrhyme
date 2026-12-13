"""Odd-one-out metrics and bootstrap confidence intervals.

Conventions
  q       (N, 3) human vote shares for images 0, 1, 2 (rows sum to 1)
  scores  (N, 3) a model's odd-one-out scores; the highest-scoring image is its answer

From pairwise similarities, image 0 is the odd one out when images 1 and 2 are
the most similar pair, so its score is s12 (likewise s02 for image 1, s01 for 2).
"""

from __future__ import annotations

import numpy as np

TIE_TOLERANCE = 1e-9


def odd_one_out_scores(s01: np.ndarray, s02: np.ndarray, s12: np.ndarray) -> np.ndarray:
    """Pairwise similarities (N,) -> odd-one-out scores (N, 3)."""
    return np.stack([s12, s02, s01], axis=1)


def cosine_scores(emb: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Odd-one-out scores from cosine similarity. emb: (n_images, D); rows: (N, 3) image indices."""
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    a, b, c = unit[rows[:, 0]], unit[rows[:, 1]], unit[rows[:, 2]]
    return odd_one_out_scores((a * b).sum(1), (a * c).sum(1), (b * c).sum(1))


def distance_scores(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Odd-one-out scores from negative Euclidean distance (for scalar or low-dimensional descriptors)."""
    values = values.reshape(len(values), -1)
    a, b, c = values[rows[:, 0]], values[rows[:, 1]], values[rows[:, 2]]
    dist = lambda x, y: np.linalg.norm(x - y, axis=1)  # noqa: E731
    return odd_one_out_scores(-dist(a, b), -dist(a, c), -dist(b, c))


def _winners(scores: np.ndarray) -> np.ndarray:
    """(N, 3) boolean mask of the top-scoring images; several are True only on an exact tie."""
    return scores >= scores.max(axis=1, keepdims=True) - TIE_TOLERANCE


def agreement_per_item(scores: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Vote share of the predicted image (the TPIPS agreement metric), per item.

    On a tie between images the prediction is a uniform random pick among them,
    so we return the expected value instead of silently favouring image 0.
    """
    win = _winners(scores)
    return (win * q).sum(1) / win.sum(1)


def hard_correct_per_item(scores: np.ndarray, q: np.ndarray) -> np.ndarray:
    """1/0 correctness against the unique human majority; NaN where humans tie (excluded)."""
    top = q.max(axis=1, keepdims=True)
    majority_mask = np.abs(q - top) <= 1e-6
    unique = majority_mask.sum(1) == 1
    win = _winners(scores)
    correct = (win & majority_mask).sum(1) / win.sum(1)
    return np.where(unique, correct, np.nan)


def human_reference_per_item(q: np.ndarray) -> np.ndarray:
    """Expected agreement of one random human vote (sum of squared shares); matches TPIPS's 67.5%."""
    return (q ** 2).sum(1)


def oracle_per_item(q: np.ndarray) -> np.ndarray:
    return q.max(1)


def _bootstrap_means(values: np.ndarray, n_boot: int, seed: int, chunk: int = 1000) -> np.ndarray:
    """Means of n_boot resamples (with replacement) of `values` along axis 0. NaNs are ignored."""
    rng = np.random.default_rng(seed)
    n = len(values)
    out = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        sample = values[idx]
        valid = (~np.isnan(sample)).sum(axis=1)
        # A resample can, rarely, contain only NaNs (tiny inputs); it has no mean and is dropped.
        means = np.where(valid > 0, np.nansum(sample, axis=1) / np.maximum(valid, 1), np.nan)
        out.append(means)
    means = np.concatenate(out)
    return means[~np.isnan(means)]


def mean_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean with a percentile bootstrap confidence interval, resampling items (triplets)."""
    values = np.asarray(values, dtype=np.float64)
    boots = _bootstrap_means(values, n_boot, seed)
    alpha = (1 - level) / 2
    return {"mean": float(np.nanmean(values)), "ci_low": float(np.quantile(boots, alpha)),
            "ci_high": float(np.quantile(boots, 1 - alpha)), "n": int(np.sum(~np.isnan(values)))}


def paired_difference_ci(a: np.ndarray, b: np.ndarray, **kwargs) -> dict:
    """Mean of (a - b) with a CI, where a and b are per-item scores of two models on the SAME items.

    Pairing matters: both models face the same easy and hard items, so resampling
    the differences gives a much tighter (and correct) interval than comparing
    two independent intervals.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs per-item scores on the same items")
    result = mean_ci(a - b, **kwargs)
    result["excludes_zero"] = result["ci_low"] > 0 or result["ci_high"] < 0
    return result


def clustered_mean_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 10_000, seed: int = 0,
                      level: float = 0.95) -> dict:
    """Mean with a CI that resamples whole groups (triplets) instead of single items.

    Needed when one triplet contributes several items (e.g. "roof shape" and "window
    shape" on the same three images): those items are not independent, and
    resampling them one by one would give falsely narrow intervals.
    """
    values = np.asarray(values, np.float64)
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        idx = rng.integers(0, len(sums), size=(min(1000, n_boot - start), len(sums)))
        boots[start:start + len(idx)] = sums[idx].sum(1) / counts[idx].sum(1)
    alpha = (1 - level) / 2
    return {"mean": float(values.mean()), "ci_low": float(np.quantile(boots, alpha)),
            "ci_high": float(np.quantile(boots, 1 - alpha)), "n": len(values), "n_groups": len(sums),
            "excludes_zero": bool(np.quantile(boots, alpha) > 0 or np.quantile(boots, 1 - alpha) < 0)}
