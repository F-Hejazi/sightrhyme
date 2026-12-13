"""E8 (gated): can grouped shape judgments train a useful "shape" head?

TPIPS has no single "shape" attribute, but ~1,800 object-specific names such as
"roof shape" or "vase shape". We pool every factor whose name contains the word
"shape" into one attribute and train a head on it (F3 features, same recipe as E4).

Gate (decided on validation, never on test): the shape head must beat the pooled
head from E3 on validation shape items, with a triplet-clustered paired bootstrap
95% CI on the difference that excludes zero. Context comparisons: the overall-only
head and raw DINOv2 cosine. The shape head is also scored on the four attributes.

Usage (CPU is fine, ~10-20 min; GPU ~1 min)
  python scripts/shape_gate.py --label-dir /content/drive/MyDrive/sightrhyme/labels
  # final test evaluation of the already-trained shape heads (no training, no selection):
  python scripts/shape_gate.py --label-dir ... --evaluate-only --split test
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import data, evaluation, heads, paths  # noqa: E402

PATTERN = r"\bshapes?\b"
GRID = {"lr": [1e-3, 3e-4], "dropout": [0.0, 0.2]}


def load_head(path: Path, device: str) -> heads.ProjectionHead:
    checkpoint = torch.load(path, map_location=device)
    dropout = checkpoint["info"]["config"]["dropout"]
    head = heads.ProjectionHead(checkpoint["in_dim"], dropout=dropout).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    return head.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=paths.FEATURES_DIR / "dinov2_vits14_224")
    parser.add_argument("--heads-dir", type=Path, default=paths.RESULTS_DIR / "heads")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--evaluate-only", action="store_true", help="load saved shape heads instead of training")
    args = parser.parse_args()
    if args.split == "test" and not args.evaluate_only:
        raise SystemExit("training selects on validation; use --evaluate-only with --split test")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = data.load_feature_cache(args.features)
    train = data.load_keyword_items(args.label_dir, cache, "train", PATTERN)
    val = data.load_keyword_items(args.label_dir, cache, args.split, PATTERN)  # the split we evaluate on
    val_attrs = data.load_items(args.label_dir, cache, args.split)
    print(f"device {device} | shape items: train {len(train.q)} ({len(set(train.triplet_ids))} triplets), "
          f"{args.split} {len(val.q)} ({len(set(val.triplet_ids))} triplets)")

    matrix = data.standardize(data.feature_matrix(cache, "F3"), data.train_image_rows(cache))
    features = torch.as_tensor(matrix, dtype=torch.float32, device=device)

    best_cfg, shape_runs = None, []
    if args.evaluate_only:
        paths_ = sorted((args.heads_dir / "runs").glob("F3__shape__s*.pt"))
        if not paths_:
            raise SystemExit("no saved shape heads; run without --evaluate-only on validation first")
        shape_runs = [load_head(p, device) for p in paths_]
        best_cfg = heads.TrainConfig(**torch.load(paths_[0], map_location="cpu")["info"]["config"])
    # Sweep (seed 0), then the chosen config with every seed.
    best_val = -1.0
    for lr, dropout in ([] if args.evaluate_only else itertools.product(GRID["lr"], GRID["dropout"])):
        cfg = heads.TrainConfig(lr=lr, dropout=dropout, max_epochs=args.max_epochs, seed=0)
        _, info = heads.train_head(features, [train], [val], cfg)
        print(f"  sweep lr={lr:g} dropout={dropout:g}: val {info['best_val_agreement']:.3f} "
              f"(epoch {info['best_epoch']}, {info['seconds']:.0f}s)", flush=True)
        if info["best_val_agreement"] > best_val:
            best_cfg, best_val = cfg, info["best_val_agreement"]

    for seed in ([] if args.evaluate_only else args.seeds):
        cfg = heads.TrainConfig(**{**best_cfg.__dict__, "seed": seed})
        head, info = heads.train_head(features, [train], [val], cfg)
        torch.save({"state_dict": head.state_dict(), "in_dim": features.shape[1], "feature_set": "F3",
                    "head": "shape", "pattern": PATTERN, "info": info},
                   args.heads_dir / "runs" / f"F3__shape__s{seed}.pt")
        shape_runs.append(head)

    def seed_mean_agreement(head_list, items):
        return np.mean([evaluation.agreement_per_item(heads.head_scores(h, features, items.rows), items.q)
                        for h in head_list], axis=0)

    pooled = [load_head(p, device) for p in sorted((args.heads_dir / "runs").glob("F3__pooled__s*.pt"))]
    overall = [load_head(p, device) for p in sorted((args.heads_dir / "runs").glob("F3__overall__s*.pt"))]
    if not pooled or not overall:
        raise SystemExit("E3 checkpoints not found; run train_heads.py first")
    shape_agree = seed_mean_agreement(shape_runs, val)
    references = {
        "pooled_head_E3": seed_mean_agreement(pooled, val),
        "overall_head": seed_mean_agreement(overall, val),
        "raw_F3_cosine": evaluation.agreement_per_item(evaluation.cosine_scores(matrix, val.rows), val.q),
        "raw_F1_cosine": evaluation.agreement_per_item(
            evaluation.cosine_scores(data.feature_matrix(cache, "F1"), val.rows), val.q),
    }
    groups = np.array(val.triplet_ids)
    comparisons = {name: evaluation.clustered_mean_ci(shape_agree - ref, groups, n_boot=args.n_boot)
                   for name, ref in references.items()}
    gate = comparisons["pooled_head_E3"]
    passed = gate["excludes_zero"] and gate["mean"] > 0

    report = {
        "pattern": PATTERN, "n_train_items": len(train.q), "n_val_items": len(val.q),
        "n_val_triplets": len(set(val.triplet_ids)), "chosen_config": best_cfg.__dict__,
        "shape_head": evaluation.clustered_mean_ci(shape_agree, groups, n_boot=args.n_boot),
        "human_reference": float(evaluation.human_reference_per_item(val.q).mean()),
        "oracle": float(evaluation.oracle_per_item(val.q).mean()),
        "references": {k: float(v.mean()) for k, v in references.items()},
        "shape_minus_reference": comparisons,
        "shape_head_on_attributes": {a: float(seed_mean_agreement(shape_runs, s).mean()) for a, s in val_attrs.items()},
        "gate_passed": bool(passed),
    }
    report["split"] = args.split
    out = args.heads_dir / f"shape_gate_{args.split}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")

    s = report["shape_head"]
    print(f"\n{args.split}, shape items (n={len(val.q)}, {report['n_val_triplets']} triplets)")
    print(f"  shape head      {s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]   "
          f"human {report['human_reference']:.3f} | oracle {report['oracle']:.3f}")
    for name, c in comparisons.items():
        print(f"  vs {name:16s} {report['references'][name]:.3f}  diff {c['mean']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")
    print("  shape head on the four attributes: "
          + ", ".join(f"{a}={v:.3f}" for a, v in report["shape_head_on_attributes"].items()))
    label = "GATE" if args.split == "val" else "Test check of the gate comparison:"
    print(f"\n{label} {'PASSED' if passed else 'NOT PASSED'} (shape head vs pooled head, triplet-clustered 95% CI)")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
