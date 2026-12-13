"""Joins labels, splits and cached features into evaluation-ready arrays.

An "item" is one (triplet, attribute) pair: three image rows in the feature
cache plus the human vote shares for that attribute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sightrhyme import labels

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYER_INDEX = {3: 0, 6: 1, 9: 2, 12: 3}  # position of each block in the cached arrays


@dataclass
class FeatureCache:
    directory: Path
    names: list[str]
    row: dict[str, int]
    meta: dict

    def array(self, key: str) -> np.ndarray:
        """Memory-mapped: only the parts actually used are read from disk."""
        return np.load(self.directory / f"{key}.npy", mmap_mode="r")


def load_feature_cache(directory: str | Path) -> FeatureCache:
    directory = Path(directory)
    if not (directory / "meta.json").exists():
        raise FileNotFoundError(f"{directory} has no meta.json: the extraction did not finish")
    names = json.loads((directory / "names.json").read_text())
    return FeatureCache(directory, names, {n: i for i, n in enumerate(names)},
                        json.loads((directory / "meta.json").read_text()))


def feature_matrix(cache: FeatureCache, name: str) -> np.ndarray:
    """(n_images, D) float32 matrix for a named feature set.

    F1  final DINOv2 embedding (384)
    F2  block-12 CLS + block-12 patch mean (768)
    F3  CLS + patch mean + patch std at blocks 3/6/9/12 (4608)
    cls_L{b}, mean_L{b}, std_L{b}   one statistic at one block (384), for the layer analysis
    hc_*   handcrafted descriptors (see HANDCRAFTED_SETS)
    """
    if name == "F1":
        return np.asarray(cache.array("cls_final"), np.float32)
    if name == "F2":
        return np.concatenate([cache.array("cls")[:, 3], cache.array("patch_mean")[:, 3]], 1).astype(np.float32)
    if name == "F3":
        parts = [cache.array(k).reshape(len(cache.names), -1) for k in ("cls", "patch_mean", "patch_std")]
        return np.concatenate(parts, 1).astype(np.float32)
    for prefix, key in (("cls_L", "cls"), ("mean_L", "patch_mean"), ("std_L", "patch_std")):
        if name.startswith(prefix):
            return np.asarray(cache.array(key)[:, LAYER_INDEX[int(name[len(prefix):])]], np.float32)
    if name in HANDCRAFTED_SETS:
        columns = [cache.meta["handcrafted_names"].index(c) for c in HANDCRAFTED_SETS[name]]
        return np.asarray(cache.array("handcrafted")[:, columns], np.float32)
    raise KeyError(f"unknown feature set {name!r}")


HANDCRAFTED_SETS = {
    "hc_warmth_b": ["lab_b_mean"],
    "hc_saturation_S": ["hsv_S_mean"],
    "hc_brightness_L": ["lab_L_mean"],
    "hc_light_direction": ["lum_right_minus_left", "lum_bottom_minus_top"],
    "hc_lab_histogram": [f"lab_hist_{i}" for i in range(512)],
}


@dataclass
class ItemSet:
    split: str
    attribute: str
    triplet_ids: list[str]
    rows: np.ndarray  # (N, 3) int, rows in the feature cache
    q: np.ndarray     # (N, 3) float, human vote shares


def load_items(label_dir: str | Path, cache: FeatureCache, split: str) -> dict[str, ItemSet]:
    """All items of one of OUR splits (train / val / test), per attribute, from configs/."""
    split_ids = json.loads((REPO_ROOT / "configs" / "splits.json").read_text())["splits"][split]
    mapping = labels.load_attribute_map(REPO_ROOT / "configs" / "attributes.json")
    wanted = set(split_ids)
    triplets = {}
    for official in ("train", "val", "test"):  # our val draws from official train + val
        for t in labels.load_split(Path(label_dir) / f"{official}_split.jsonl"):
            if t.triplet_id in wanted:
                triplets[t.triplet_id] = t
    if len(triplets) != len(wanted):
        raise ValueError(f"{len(wanted) - len(triplets)} {split} triplets not found in the label files")

    items = {}
    for attribute, names in mapping.items():
        ids, rows, q = [], [], []
        for tid in split_ids:
            probs = labels.attribute_probs(triplets[tid], names)
            if probs is None:
                continue
            ids.append(tid)
            rows.append([cache.row[f"{tid}_{k}.png"] for k in range(3)])
            q.append(probs)
        items[attribute] = ItemSet(split, attribute, ids, np.array(rows, np.int64).reshape(-1, 3),
                                   np.array(q, np.float64).reshape(-1, 3))
    return items


def train_image_rows(cache: FeatureCache) -> np.ndarray:
    """Rows of every image in our training split (used to fit standardization statistics)."""
    split_ids = json.loads((REPO_ROOT / "configs" / "splits.json").read_text())["splits"]["train"]
    return np.array([cache.row[f"{tid}_{k}.png"] for tid in split_ids for k in range(3)], np.int64)


def standardize(matrix: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Z-score each dimension with statistics from fit_rows (training images only, never val/test).

    DINOv2 hidden states have a few dimensions with very large values that would
    otherwise dominate cosine similarity, and concatenated blocks differ in scale.
    """
    mean = matrix[fit_rows].mean(0)
    std = matrix[fit_rows].std(0)
    return (matrix - mean) / np.maximum(std, 1e-6)


def load_keyword_items(label_dir: str | Path, cache: FeatureCache, split: str, pattern: str) -> ItemSet:
    """Items for every factor whose normalized name matches a regex (e.g. all '... shape' factors).

    Unlike load_items, one triplet can contribute several items ("roof shape" and
    "window shape" on the same images), so statistics must resample by triplet.
    """
    import re

    regex = re.compile(pattern)
    split_ids = set(json.loads((REPO_ROOT / "configs" / "splits.json").read_text())["splits"][split])
    ids, rows, q = [], [], []
    for official in ("train", "val", "test"):
        for t in labels.load_split(Path(label_dir) / f"{official}_split.jsonl"):
            if t.triplet_id not in split_ids:
                continue
            for name in sorted(t.factors):
                if regex.search(name):
                    ids.append(t.triplet_id)
                    rows.append([cache.row[f"{t.triplet_id}_{k}.png"] for k in range(3)])
                    q.append(t.factors[name])
    return ItemSet(split, pattern, ids, np.array(rows, np.int64).reshape(-1, 3), np.array(q, np.float64).reshape(-1, 3))
