"""Lightweight projection heads trained on frozen features with the odd-one-out objective.

A head maps a cached feature vector to a 128-d unit vector. For a triplet, the
cosine similarities between the three embeddings give odd-one-out logits
[s12, s02, s01] / tau, and the loss is cross-entropy against the human vote
shares (soft labels), so a 60/40 split teaches the model that the case is ambiguous.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sightrhyme import evaluation


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 128, dropout: float = 0.0,
                 init_tau: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, out_dim))
        # Learned temperature (stored as a log so it stays positive). 0.05 is the value TPIPS used.
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau)))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)

    def odd_one_out_logits(self, triplet_features: torch.Tensor) -> torch.Tensor:
        """(B, 3, D) features -> (B, 3) logits; logit k is high when the OTHER two images are similar."""
        e = self.embed(triplet_features)
        s01 = (e[:, 0] * e[:, 1]).sum(-1)
        s02 = (e[:, 0] * e[:, 2]).sum(-1)
        s12 = (e[:, 1] * e[:, 2]).sum(-1)
        return torch.stack([s12, s02, s01], dim=1) / self.log_tau.exp()


def soft_cross_entropy(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return -(q * F.log_softmax(logits, dim=1)).sum(1).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.0
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 5  # stop after this many epochs without validation improvement
    seed: int = 0


@torch.no_grad()
def head_scores(head: ProjectionHead, features: torch.Tensor, rows: np.ndarray, batch: int = 4096) -> np.ndarray:
    """Odd-one-out scores (N, 3) for item rows, with the head in eval mode (dropout off)."""
    head.eval()
    out = []
    for start in range(0, len(rows), batch):
        idx = torch.as_tensor(rows[start:start + batch], device=features.device)
        out.append(head.odd_one_out_logits(features[idx]).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


def mean_agreement(head, features, item_sets) -> float:
    """Average over attributes of the mean agreement on each attribute's items."""
    return float(np.mean([evaluation.agreement_per_item(head_scores(head, features, s.rows), s.q).mean()
                          for s in item_sets]))


def train_head(features: torch.Tensor, train_sets: list, val_sets: list, cfg: TrainConfig) -> tuple:
    """Train one head on the union of `train_sets`; select the epoch by mean agreement on `val_sets`.

    Returns (head with the best validation weights, info dict).
    """
    torch.manual_seed(cfg.seed)
    device = features.device
    rows = torch.as_tensor(np.concatenate([s.rows for s in train_sets]), device=device)
    q = torch.as_tensor(np.concatenate([s.q for s in train_sets]), dtype=torch.float32, device=device)
    head = ProjectionHead(features.shape[1], dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)

    best_val, best_state, best_epoch, history = -1.0, None, 0, []
    start = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        head.train()
        order = torch.randperm(len(rows), generator=generator).to(device)
        total = 0.0
        for begin in range(0, len(order), cfg.batch_size):
            batch = order[begin:begin + cfg.batch_size]
            loss = soft_cross_entropy(head.odd_one_out_logits(features[rows[batch]]), q[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        val = mean_agreement(head, features, val_sets)
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_agreement": val,
                        "tau": float(head.log_tau.detach().exp())})
        if val > best_val:
            best_val, best_epoch, best_state = val, epoch, copy.deepcopy(head.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break
    head.load_state_dict(best_state)
    head.eval()
    info = {"config": asdict(cfg), "best_epoch": best_epoch, "best_val_agreement": best_val,
            "epochs_run": len(history), "seconds": round(time.time() - start, 1),
            "parameters": count_parameters(head), "history": history}
    return head, info
