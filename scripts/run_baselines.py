"""T5/T6: baselines E0 (non-learned references) and E1 (raw DINOv2 similarity), per attribute.

Nothing here is trained, so these numbers are the floor the learned heads must beat.
Run on our validation split while developing; the test split is evaluated once, at the end.

Outputs (in --out-dir)
  baselines_<split>.json / .csv        agreement and hard accuracy with 95% bootstrap CIs
  per_item/<split>/<method>.npz        per-item scores, reused later for paired comparisons

Usage
  python scripts/run_baselines.py --label-dir /content/tpips --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import data, evaluation, paths  # noqa: E402

DINO_SETS = ["F1", "F2", "F3"] + [f"{s}_L{b}" for s in ("cls", "mean", "std") for b in (3, 6, 9, 12)]


def method_scores(cache, label_dir, items) -> dict[str, dict[str, np.ndarray]]:
    """method name -> attribute -> (N, 3) odd-one-out scores."""
    train_rows = data.train_image_rows(cache)
    train_items = data.load_items(label_dir, cache, "train")
    out = {}

    # E0a: constant position. Picks, per attribute, the position most often chosen
    # by humans on OUR TRAIN split, then applies it everywhere. Uses no image at all.
    out["E0_constant_position"] = {}
    for attr, its in items.items():
        k = int(np.argmax(train_items[attr].q.mean(0)))
        scores = np.zeros((len(its.q), 3))
        scores[:, k] = 1
        out["E0_constant_position"][attr] = scores

    # E0b: handcrafted descriptors.
    for name in data.HANDCRAFTED_SETS:
        matrix = data.feature_matrix(cache, name)
        scorer = evaluation.cosine_scores if name == "hc_lab_histogram" else evaluation.distance_scores
        out[f"E0_{name}"] = {a: scorer(matrix, its.rows) for a, its in items.items()}

    # E1: raw DINOv2 cosine. F1 as-is (the standard embedding), then every set standardized
    # with training-image statistics.
    f1 = data.feature_matrix(cache, "F1")
    out["E1_F1_raw"] = {a: evaluation.cosine_scores(f1, its.rows) for a, its in items.items()}
    for name in DINO_SETS:
        matrix = data.standardize(data.feature_matrix(cache, name), train_rows)
        out[f"E1_{name}"] = {a: evaluation.cosine_scores(matrix, its.rows) for a, its in items.items()}
        del matrix  # F3 is ~1.3 GB; free it before the next set
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label-dir", type=Path, required=True, help="folder with the TPIPS *_split.jsonl files")
    parser.add_argument("--features", type=Path, default=paths.FEATURES_DIR / "dinov2_vits14_224")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    start = time.time()
    cache = data.load_feature_cache(args.features)
    items = data.load_items(args.label_dir, cache, args.split)
    scores = method_scores(cache, args.label_dir, items)

    per_item_dir = args.out_dir / "per_item" / args.split
    per_item_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for attr, its in items.items():
        for ref_name, values in (("REF_human", evaluation.human_reference_per_item(its.q)),
                                 ("REF_oracle", evaluation.oracle_per_item(its.q)),
                                 ("E0_random", np.full(len(its.q), 1 / 3))):
            rows.append({"method": ref_name, "attribute": attr,
                         **{f"agreement_{k}": v for k, v in evaluation.mean_ci(values, args.n_boot).items()}})
    for method, by_attr in scores.items():
        saved = {}
        for attr, sc in by_attr.items():
            q = items[attr].q
            agree = evaluation.agreement_per_item(sc, q)
            hard = evaluation.hard_correct_per_item(sc, q)
            saved[attr] = agree
            row = {"method": method, "attribute": attr}
            row.update({f"agreement_{k}": v for k, v in evaluation.mean_ci(agree, args.n_boot).items()})
            row.update({f"hard_{k}": v for k, v in evaluation.mean_ci(hard, args.n_boot).items()})
            rows.append(row)
        np.savez(per_item_dir / f"{method}.npz", **saved)

    stem = args.out_dir / f"baselines_{args.split}"
    stem.with_suffix(".json").write_text(json.dumps(
        {"split": args.split, "features": str(args.features), "feature_meta_commit": cache.meta.get("git_commit"),
         "n_boot": args.n_boot, "results": rows}, indent=1) + "\n")
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "method", k != "attribute", k))
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Readable table: agreement per attribute (95% CI half-width in brackets).
    attrs = list(items)
    print(f"Split: {args.split} | items: " + ", ".join(f"{a}={len(items[a].q)}" for a in attrs))
    print(f"\n{'method':26s}" + "".join(f"{a[:16]:>18s}" for a in attrs))
    for method in dict.fromkeys(r["method"] for r in rows):
        cells = []
        for a in attrs:
            r = next(r for r in rows if r["method"] == method and r["attribute"] == a)
            half = (r["agreement_ci_high"] - r["agreement_ci_low"]) / 2
            cells.append(f"{r['agreement_mean']:.3f} (±{half:.3f})")
        print(f"{method:26s}" + "".join(f"{c:>18s}" for c in cells))
    print(f"\nWrote {stem}.json/.csv and per-item scores in {per_item_dir} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
