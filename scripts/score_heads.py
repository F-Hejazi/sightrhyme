"""Final evaluation: score every saved head (E3-E5) on a split, without any training or selection.

This is the step that touches the test split. Every choice (settings, epochs,
feature sets) was already fixed on validation by train_heads.py; here the saved
heads are only applied.

Outputs (in --heads-dir)
  <split>_scores/<fs>__<head>__s<seed>.npz   (N, 3) scores per attribute (read by analyze_specificity.py)
  summary_<split>.json / .csv               agreement + hard accuracy, seed mean/sd and bootstrap CI

Usage
  python scripts/score_heads.py --label-dir /content/drive/MyDrive/sightrhyme/labels --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import data, evaluation, heads, paths  # noqa: E402

RUN_NAME = re.compile(r"(?P<fs>F\d)__(?P<head>.+)__s(?P<seed>\d+)")
ATTRIBUTES = ["camera_distance", "lighting_warmth", "lighting_direction", "color_saturation"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--features", type=Path, default=paths.FEATURES_DIR / "dinov2_vits14_224")
    parser.add_argument("--heads-dir", type=Path, default=paths.RESULTS_DIR / "heads")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = data.load_feature_cache(args.features)
    items = data.load_items(args.label_dir, cache, args.split)
    train_rows = data.train_image_rows(cache)
    # Validation scores already exist from training; re-scoring them goes to a separate folder (a consistency check).
    out_dir = args.heads_dir / ("test_scores" if args.split == "test" else "val_scores_rescored")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = defaultdict(list)  # feature set -> checkpoint paths (shape heads are evaluated by shape_gate.py)
    for path in sorted((args.heads_dir / "runs").glob("*.pt")):
        match = RUN_NAME.fullmatch(path.stem)
        if match and match["head"] != "shape":
            runs[match["fs"]].append(path)
    if not runs:
        raise SystemExit(f"no checkpoints in {args.heads_dir / 'runs'}")

    per_item = defaultdict(lambda: defaultdict(list))  # (fs, head) -> attribute -> [agreement per seed]
    hard_items = defaultdict(lambda: defaultdict(list))
    for fs, paths_ in runs.items():
        matrix = data.standardize(data.feature_matrix(cache, fs), train_rows)  # same train-only statistics
        features = torch.as_tensor(matrix, dtype=torch.float32, device=device)
        del matrix
        for path in paths_:
            checkpoint = torch.load(path, map_location=device)
            head = heads.ProjectionHead(checkpoint["in_dim"], dropout=checkpoint["info"]["config"]["dropout"]).to(device)
            head.load_state_dict(checkpoint["state_dict"])
            scores = {a: heads.head_scores(head, features, s.rows) for a, s in items.items()}
            np.savez(out_dir / f"{path.stem}.npz", **scores)
            key = (fs, checkpoint["head"])
            for a, s in items.items():
                per_item[key][a].append(evaluation.agreement_per_item(scores[a], s.q))
                hard_items[key][a].append(evaluation.hard_correct_per_item(scores[a], s.q))
        print(f"{fs}: scored {len(paths_)} heads", flush=True)
        del features

    rows = []
    for (fs, head_name), by_attr in per_item.items():
        for a, seeds in by_attr.items():
            seed_means = [s.mean() for s in seeds]
            ci = evaluation.mean_ci(np.mean(seeds, axis=0), n_boot=args.n_boot)
            with warnings.catch_warnings():  # items where humans tie are NaN in every seed: excluded by design
                warnings.simplefilter("ignore", category=RuntimeWarning)
                hard_mean = np.nanmean(hard_items[(fs, head_name)][a], axis=0)
            hard = evaluation.mean_ci(hard_mean, n_boot=args.n_boot)
            rows.append({"feature_set": fs, "head": head_name, "attribute": a, "n_seeds": len(seeds),
                         "agreement_seed_mean": round(float(np.mean(seed_means)), 4),
                         "agreement_seed_sd": round(float(np.std(seed_means)), 4),
                         "ci_low": round(ci["ci_low"], 4), "ci_high": round(ci["ci_high"], 4),
                         "hard_accuracy": round(hard["mean"], 4), "n_items": ci["n"]})
    stem = args.heads_dir / f"summary_{args.split}"
    stem.with_suffix(".json").write_text(json.dumps({"split": args.split, "results": rows}, indent=1) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{args.split} agreement, mean over seeds [95% bootstrap CI]")
    print(f"{'feature set / head':24s}" + "".join(f"{a[:16]:>24s}" for a in ATTRIBUTES))
    for fs in sorted(runs):
        for label, pick in (("specific", lambda a: f"specific:{a}"), ("pooled", lambda a: "pooled"),
                            ("overall-only", lambda a: "overall")):
            cells = [next((r for r in rows if r["feature_set"] == fs and r["head"] == pick(a) and r["attribute"] == a), None)
                     for a in ATTRIBUTES]
            if None in cells:
                continue
            print(f"{fs + ' ' + label:24s}" + "".join(
                f"{c['agreement_seed_mean']:>10.3f} [{c['ci_low']:.3f},{c['ci_high']:.3f}]" for c in cells))
    overall_rows = [r for r in rows if r["head"] == "overall" and r["attribute"] == "overall"]
    for r in overall_rows:
        print(f"{r['feature_set']} overall-only head on 'overall': {r['agreement_seed_mean']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")
    print(f"\nWrote {out_dir} and {stem}.json/.csv")


if __name__ == "__main__":
    main()
