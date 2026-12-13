"""Gallery retrieval with trained heads: shared by the E7 evaluation and the demo app."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sightrhyme import data, heads

HEAD_LABELS = {
    "specific:camera_distance": "Camera distance",
    "specific:lighting_warmth": "Lighting warmth",
    "specific:lighting_direction": "Lighting direction",
    "specific:color_saturation": "Color saturation",
    "overall": "Overall",
}


@dataclass
class Gallery:
    directory: Path
    ids: list[str]
    labels: list[list[str]]
    info: list[dict]       # license, author, URLs for attribution
    cache: data.FeatureCache

    def image_path(self, i: int) -> Path:
        return self.directory / "images" / f"{self.ids[i]}.jpg"


def load_gallery(directory: str | Path) -> Gallery:
    directory = Path(directory)
    cache = data.load_feature_cache(directory / "features")
    entries = {e["id"]: e for e in json.loads((directory / "gallery.json").read_text())["images"]}
    ids = cache.names  # feature row order
    return Gallery(directory, ids, [entries[i]["labels"] for i in ids], [entries[i] for i in ids], cache)


def standardized(gallery: Gallery, feature_set: str) -> np.ndarray:
    """Gallery features on the TPIPS-training scale (the statistics the heads were trained with)."""
    stats = np.load(gallery.directory / "standardization.npz")
    matrix = data.feature_matrix(gallery.cache, feature_set)
    return (matrix - stats[f"{feature_set}_mean"]) / np.maximum(stats[f"{feature_set}_std"], 1e-6)


def load_head(path: Path, device: str = "cpu") -> heads.ProjectionHead:
    checkpoint = torch.load(path, map_location=device)
    head = heads.ProjectionHead(checkpoint["in_dim"], dropout=checkpoint["info"]["config"]["dropout"]).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    return head.eval()


def head_paths(heads_dir: Path, feature_set: str, head_name: str) -> list[Path]:
    found = sorted((Path(heads_dir) / "runs").glob(f"{feature_set}__{head_name.replace(':', '-')}__s*.pt"))
    if not found:
        raise FileNotFoundError(f"no checkpoints for {feature_set} / {head_name}")
    return found


@torch.no_grad()
def embed(head: heads.ProjectionHead, features: np.ndarray) -> np.ndarray:
    """(n, D) standardized features -> (n, 128) unit vectors."""
    device = next(head.parameters()).device
    out = [head.embed(torch.as_tensor(features[i:i + 4096], dtype=torch.float32, device=device)).cpu().numpy()
           for i in range(0, len(features), 4096)]
    return np.concatenate(out)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def rank(query: np.ndarray, gallery_emb: np.ndarray, k: int, semantic_query: np.ndarray | None = None,
         semantic_gallery: np.ndarray | None = None, diversity: float = 0.0, exclude: int | None = None):
    """Top-k gallery indices for one query.

    score = attribute similarity - diversity * semantic similarity (TPIPS-style reranking:
    a positive `diversity` favors images that match the attribute but show different content).
    """
    score = gallery_emb @ query
    if diversity and semantic_query is not None:
        score = score - diversity * (semantic_gallery @ semantic_query)
    if exclude is not None:
        score[exclude] = -np.inf
    top = np.argpartition(-score, k)[:k]
    return top[np.argsort(-score[top])], score
