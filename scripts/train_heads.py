"""T7: train projection heads (E3 shared, E4 attribute-specific, E5 feature grid) on cached features.

Head types, each trained on every feature set:
  specific:<attribute>  one head per attribute, trained only on that attribute's judgments (E4)
  pooled                one head on the pooled judgments of all four attributes, no condition (E3)
  overall               one head on the "overall" factor (reference)

Procedure (all selection on OUR validation split; the test split is never read here)
  1. Sweep: seed 0, small grid of learning rate x dropout, early stopping on validation agreement.
  2. Final: best config per (feature set, head type), trained with seeds 0, 1, 2.
  3. Every final head is scored on EVERY attribute's validation items (needed for E6 leakage).

Outputs (in --out-dir)
  sweep.csv                          one row per sweep run
  runs/<fs>__<head>__s<seed>.pt      weights + config + training history
  val_scores/<fs>__<head>__s<seed>.npz   (N, 3) scores per attribute on validation items
  summary_val.json / .csv            agreement per (feature set, head, attribute): seed mean/sd + bootstrap CI

Usage
  python scripts/train_heads.py --label-dir /content/tpips
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import data, evaluation, heads, paths  # noqa: E402

ATTRIBUTES = ["camera_distance", "lighting_warmth", "lighting_direction", "color_saturation"]
GRID = {"lr": [1e-3, 3e-4], "dropout": [0.0, 0.2]}


def head_types() -> dict[str, tuple[list[str], list[str]]]:
    """head name -> (attributes it trains on, attributes its validation selection uses)."""
    types = {f"specific:{a}": ([a], [a]) for a in ATTRIBUTES}
    types["pooled"] = (ATTRIBUTES, ATTRIBUTES)
    types["overall"] = (["overall"], ["overall"])
    return types


def run_name(fs: str, head: str, seed: int) -> str:
    return f"{fs}__{head.replace(':', '-')}__s{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=paths.FEATURES_DIR / "dinov2_vits14_224")
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR / "heads")
    parser.add_argument("--feature-sets", nargs="+", default=["F1", "F2", "F3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for sub in ("runs", "val_scores"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)
    cache = data.load_feature_cache(args.features)
    train_items = data.load_items(args.label_dir, cache, "train")
    val_items = data.load_items(args.label_dir, cache, "val")
    train_rows = data.train_image_rows(cache)
    types = head_types()
    print(f"device {device} | train items: " + ", ".join(f"{a}={len(s.q)}" for a, s in train_items.items()))

    sweep_rows, summary_rows = [], []
    start = time.time()
    for fs in args.feature_sets:
        matrix = data.standardize(data.feature_matrix(cache, fs), train_rows)
        features = torch.as_tensor(matrix, dtype=torch.float32, device=device)
        del matrix
        print(f"\n=== {fs}: {features.shape[1]} dims ===")

        for head_name, (train_on, select_on) in types.items():
            train_sets = [train_items[a] for a in train_on]
            select_sets = [val_items[a] for a in select_on]

            # 1. Sweep with seed 0.
            best_cfg, best_val = None, -1.0
            for lr, dropout in itertools.product(GRID["lr"], GRID["dropout"]):
                cfg = heads.TrainConfig(lr=lr, dropout=dropout, max_epochs=args.max_epochs, seed=0)
                _, info = heads.train_head(features, train_sets, select_sets, cfg)
                sweep_rows.append({"feature_set": fs, "head": head_name, "lr": lr, "dropout": dropout,
                                   "best_epoch": info["best_epoch"], "val_agreement": round(info["best_val_agreement"], 4),
                                   "seconds": info["seconds"]})
                if info["best_val_agreement"] > best_val:
                    best_cfg, best_val = cfg, info["best_val_agreement"]

            # 2. Final runs with every seed, 3. scored on every attribute.
            per_seed = {a: [] for a in val_items}
            for seed in args.seeds:
                cfg = heads.TrainConfig(**{**best_cfg.__dict__, "seed": seed})
                head, info = heads.train_head(features, train_sets, select_sets, cfg)
                name = run_name(fs, head_name, seed)
                torch.save({"state_dict": head.state_dict(), "in_dim": features.shape[1], "feature_set": fs,
                            "head": head_name, "info": info}, args.out_dir / "runs" / f"{name}.pt")
                scores = {a: heads.head_scores(head, features, s.rows) for a, s in val_items.items()}
                np.savez(args.out_dir / "val_scores" / f"{name}.npz", **scores)
                for a, s in val_items.items():
                    per_seed[a].append(evaluation.agreement_per_item(scores[a], s.q))
            for a, runs in per_seed.items():
                seed_means = [r.mean() for r in runs]
                ci = evaluation.mean_ci(np.mean(runs, axis=0), n_boot=args.n_boot)
                summary_rows.append({"feature_set": fs, "head": head_name, "attribute": a,
                                     "lr": best_cfg.lr, "dropout": best_cfg.dropout,
                                     "parameters": info["parameters"],
                                     "agreement_seed_mean": round(float(np.mean(seed_means)), 4),
                                     "agreement_seed_sd": round(float(np.std(seed_means)), 4),
                                     "ci_low": round(ci["ci_low"], 4), "ci_high": round(ci["ci_high"], 4),
                                     "n_items": ci["n"]})
            own = [r for r in summary_rows if r["feature_set"] == fs and r["head"] == head_name
                   and r["attribute"] in select_on]
            print(f"  {head_name:30s} lr={best_cfg.lr:g} dropout={best_cfg.dropout:g} | "
                  + ", ".join(f"{r['attribute']}={r['agreement_seed_mean']:.3f}±{r['agreement_seed_sd']:.3f}" for r in own)
                  + f" | {time.time() - start:.0f}s", flush=True)
        del features
        if device == "cuda":
            torch.cuda.empty_cache()

    for name, rows in (("sweep", sweep_rows), ("summary_val", summary_rows)):
        with (args.out_dir / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out_dir / "summary_val.json").write_text(json.dumps(
        {"features": str(args.features), "feature_meta_commit": cache.meta.get("git_commit"),
         "grid": GRID, "seeds": args.seeds, "results": summary_rows}, indent=1) + "\n")

    # Compact view: each attribute's own specific head vs the shared heads.
    print(f"\nValidation agreement (mean over {len(args.seeds)} seeds)")
    print(f"{'feature set / head':24s}" + "".join(f"{a[:16]:>18s}" for a in ATTRIBUTES))
    for fs in args.feature_sets:
        for label, pick in (("specific", lambda a: f"specific:{a}"), ("pooled", lambda a: "pooled"),
                            ("overall-only", lambda a: "overall")):
            cells = [next(r for r in summary_rows if r["feature_set"] == fs and r["head"] == pick(a)
                          and r["attribute"] == a) for a in ATTRIBUTES]
            print(f"{fs + ' ' + label:24s}" + "".join(f"{c['agreement_seed_mean']:>12.3f} ±{c['agreement_seed_sd']:.3f}" for c in cells))
    print(f"\nDone in {(time.time() - start) / 60:.1f} min -> {args.out_dir}")


if __name__ == "__main__":
    main()
