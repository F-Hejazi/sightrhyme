"""T8 (E6) + significance tests: does conditioning make each head respond to ITS attribute?

Reads the per-item scores saved by train_heads.py (validation) or score_heads.py (test).

1. Paired comparisons (RQ1, RQ3): specific head vs pooled head, and vs the best untrained
   baseline, per attribute, with paired bootstrap CIs on the same items.
2. Leakage matrix (RQ3): every head scored against every attribute's human labels, next to
   the human cross-attribute matrix (how well one attribute's votes predict another's).
3. Conflict test (RQ3): on triplets where humans pick DIFFERENT odd images for attributes A
   and B, how often head A matches A's majority AND head B matches B's.
   Any condition-independent model scores 0 by construction; independent random guesses 1/9.

Usage
  python scripts/analyze_specificity.py --label-dir /content/tpips --split val
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import data, evaluation, paths  # noqa: E402

ATTRIBUTES = ["camera_distance", "lighting_warmth", "lighting_direction", "color_saturation"]


def load_seed_scores(scores_dir: Path, fs: str, head: str) -> list[dict[str, np.ndarray]]:
    files = sorted(scores_dir.glob(f"{fs}__{head.replace(':', '-')}__s*.npz"))
    if not files:
        raise FileNotFoundError(f"no score files for {fs} / {head} in {scores_dir}")
    return [dict(np.load(f)) for f in files]


def seed_mean(per_seed: list[dict], attr: str, fn, q: np.ndarray) -> np.ndarray:
    """Per-item metric averaged over seeds (keeps the item axis for paired bootstrap)."""
    return np.mean([fn(s[attr], q) for s in per_seed], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--features", type=Path, default=paths.FEATURES_DIR / "dinov2_vits14_224")
    parser.add_argument("--heads-dir", type=Path, default=paths.RESULTS_DIR / "heads")
    parser.add_argument("--feature-set", default="F3")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    cache = data.load_feature_cache(args.features)
    items = data.load_items(args.label_dir, cache, args.split)
    scores_dir = args.heads_dir / f"{args.split}_scores"
    fs = args.feature_set
    specific = {a: load_seed_scores(scores_dir, fs, f"specific:{a}") for a in ATTRIBUTES}
    pooled = load_seed_scores(scores_dir, fs, "pooled")
    overall = load_seed_scores(scores_dir, fs, "overall")
    agree, hard = evaluation.agreement_per_item, evaluation.hard_correct_per_item
    report = {"split": args.split, "feature_set": fs, "n_seeds": len(pooled)}

    # 1. Paired comparisons on the same items.
    baseline_dir = args.heads_dir.parent / "per_item" / args.split  # written by run_baselines.py
    baselines = {f.stem: dict(np.load(f)) for f in sorted(baseline_dir.glob("*.npz"))}
    comparisons = []
    for a in ATTRIBUTES:
        q = items[a].q
        spec = seed_mean(specific[a], a, agree, q)
        pool = seed_mean(pooled, a, agree, q)
        # Strongest untrained method for this attribute, chosen on THIS split (favours the baseline).
        best_name = max(baselines, key=lambda m: baselines[m][a].mean())
        rows = {"attribute": a, "n_items": len(q), "specific": float(spec.mean()), "pooled": float(pool.mean()),
                "best_baseline": best_name, "best_baseline_agreement": float(baselines[best_name][a].mean()),
                "specific_minus_pooled": evaluation.paired_difference_ci(spec, pool, n_boot=args.n_boot),
                "specific_minus_best_baseline": evaluation.paired_difference_ci(spec, baselines[best_name][a],
                                                                                 n_boot=args.n_boot)}
        comparisons.append(rows)
    report["comparisons"] = comparisons

    # 2. Leakage matrix. Diagonal: all items of the attribute. Off-diagonal: triplets labelled for both
    #    attributes, so the head and the human cross-attribute reference use exactly the same items.
    position = {a: {t: i for i, t in enumerate(items[a].triplet_ids)} for a in ATTRIBUTES}
    head_sets = {f"specific:{a}": specific[a] for a in ATTRIBUTES} | {"pooled": pooled, "overall": overall}
    leakage, human = {}, {}
    for target in ATTRIBUTES:
        q_t = items[target].q
        for name, per_seed in head_sets.items():
            source = name.split(":")[1] if name.startswith("specific:") else None
            if source and source != target:
                idx = [position[target][t] for t in items[source].triplet_ids if t in position[target]]
                value = seed_mean(per_seed, target, agree, q_t)[idx].mean()
            else:
                value = seed_mean(per_seed, target, agree, q_t).mean()
            leakage[f"{name}|{target}"] = round(float(value), 4)
        for source in ATTRIBUTES:
            if source == target:
                human[f"{source}|{target}"] = round(float(evaluation.human_reference_per_item(q_t).mean()), 4)
                continue
            shared = [t for t in items[source].triplet_ids if t in position[target]]
            q_s = items[source].q[[position[source][t] for t in shared]]
            q_tt = q_t[[position[target][t] for t in shared]]
            # A random vote cast for the SOURCE attribute, scored against the TARGET attribute's votes.
            human[f"{source}|{target}"] = round(float((q_s * q_tt).sum(1).mean()), 4)
    report["leakage_matrix"], report["human_cross_matrix"] = leakage, human

    # 3. Conflict test.
    conflicts = []
    for a, b in itertools.combinations(ATTRIBUTES, 2):
        shared = [t for t in items[a].triplet_ids if t in position[b]]
        ia = np.array([position[a][t] for t in shared], int)
        ib = np.array([position[b][t] for t in shared], int)
        qa, qb = items[a].q[ia], items[b].q[ib]
        ma, mb = np.array([evaluation_majority(x) for x in qa]), np.array([evaluation_majority(x) for x in qb])
        keep = (ma >= 0) & (mb >= 0) & (ma != mb)
        if keep.sum() == 0:
            continue
        ia, ib, qa, qb = ia[keep], ib[keep], qa[keep], qb[keep]

        def joint(head_a, head_b):
            return np.mean([hard(sa[a][ia], qa) * hard(sb[b][ib], qb) for sa, sb in zip(head_a, head_b)], axis=0)

        spec_joint = joint(specific[a], specific[b])
        row = {"pair": f"{a}|{b}", "n_conflicts": int(keep.sum()),
               "specific_heads": evaluation.mean_ci(spec_joint, n_boot=args.n_boot),
               "pooled_head": float(joint(pooled, pooled).mean()),
               "overall_head": float(joint(overall, overall).mean()),
               "random": 1 / 9,
               # One random vote per attribute, each matching its own majority.
               "human_reference": float((qa.max(1) * qb.max(1)).mean())}
        conflicts.append(row)
    report["conflict_test"] = conflicts

    out = args.heads_dir / f"specificity_{args.split}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")

    # Printout.
    print(f"Split: {args.split} | feature set {fs} | seeds: {len(pooled)}\n")
    print("1. Specific head vs pooled head and vs the best untrained baseline (paired 95% CI)")
    for r in comparisons:
        d1, d2 = r["specific_minus_pooled"], r["specific_minus_best_baseline"]
        print(f"  {r['attribute']:20s} n={r['n_items']:5d}  specific {r['specific']:.3f} | pooled {r['pooled']:.3f} "
              f"| diff {d1['mean']:+.3f} [{d1['ci_low']:+.3f}, {d1['ci_high']:+.3f}]")
        print(f"  {'':20s} {'':7s}  vs {r['best_baseline']} {r['best_baseline_agreement']:.3f} "
              f"| diff {d2['mean']:+.3f} [{d2['ci_low']:+.3f}, {d2['ci_high']:+.3f}]")
    print("\n2. Leakage matrix: rows = head, columns = attribute whose labels are used")
    print(f"  {'head':28s}" + "".join(f"{t[:14]:>16s}" for t in ATTRIBUTES))
    for name in head_sets:
        print(f"  {name:28s}" + "".join(f"{leakage[f'{name}|{t}']:>16.3f}" for t in ATTRIBUTES))
    print("   human cross-attribute reference: rows = attribute whose votes are used")
    for s in ATTRIBUTES:
        print(f"  {'human:' + s:28s}" + "".join(f"{human[f'{s}|{t}']:>16.3f}" for t in ATTRIBUTES))
    print("\n3. Conflict test: joint accuracy on triplets where humans disagree across the two attributes")
    print(f"  {'pair':40s} {'n':>4s} {'specific (95% CI)':>24s} {'pooled':>7s} {'overall':>8s} {'random':>7s} {'human':>6s}")
    for r in conflicts:
        s = r["specific_heads"]
        print(f"  {r['pair']:40s} {r['n_conflicts']:4d} {s['mean']:9.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}] "
              f"{r['pooled_head']:7.3f} {r['overall_head']:8.3f} {r['random']:7.3f} {r['human_reference']:6.3f}")
    print(f"\nWrote {out}")


def evaluation_majority(q_row: np.ndarray) -> int:
    """Index of the unique human majority, or -1 on a tie."""
    top = q_row.max()
    winners = np.flatnonzero(np.abs(q_row - top) <= 1e-6)
    return int(winners[0]) if len(winners) == 1 else -1


if __name__ == "__main__":
    main()
