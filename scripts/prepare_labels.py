"""T2: validate the TPIPS labels, freeze our train/val/test split, and audit the data.

Outputs
  configs/splits.json        triplet ids per split (committed: it defines our dataset)
  <out-dir>/label_audit.json every number reported in the paper's Data section

Usage
  python scripts/prepare_labels.py --data-dir /content/tpips --out-dir /content/drive/MyDrive/sightrhyme/results

Running it twice gives identical output. If configs/splits.json already exists,
the script checks that it matches instead of overwriting it.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without installing the package

from sightrhyme import labels  # noqa: E402

VAL_FRACTION = 0.10
VAL_SALT = "sightrhyme-val-v1"  # changing this changes the split; never edit casually
SPLITS_FILE = REPO_ROOT / "configs" / "splits.json"
ATTRIBUTES_FILE = REPO_ROOT / "configs" / "attributes.json"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def goes_to_val(triplet_id: str) -> bool:
    """Deterministic 10% holdout from a hash of the id.

    A hash (not a seeded shuffle) gives the same answer on any machine and any
    library version, and a triplet's assignment never depends on the others.
    """
    value = int(hashlib.sha256(f"{VAL_SALT}:{triplet_id}".encode()).hexdigest()[:8], 16)
    return value % 10_000 < VAL_FRACTION * 10_000


def build_splits(official: dict[str, list[labels.Triplet]]) -> dict[str, list[str]]:
    """Our splits: train minus holdout; val = holdout + official val (185); test = official test, untouched."""
    train_ids = [t.triplet_id for t in official["train"]]
    holdout = [i for i in train_ids if goes_to_val(i)]
    return {
        "train": sorted(i for i in train_ids if not goes_to_val(i)),
        "val": sorted(holdout + [t.triplet_id for t in official["val"]]),
        "test": sorted(t.triplet_id for t in official["test"]),
    }


def check_disjoint(official: dict[str, list[labels.Triplet]]) -> None:
    """No triplet id and no image file may appear in two official splits."""
    for a, b in itertools.combinations(official, 2):
        ids_a = {t.triplet_id for t in official[a]}
        ids_b = {t.triplet_id for t in official[b]}
        paths_a = {p for t in official[a] for p in t.image_paths}
        paths_b = {p for t in official[b] for p in t.image_paths}
        if ids_a & ids_b or paths_a & paths_b:
            raise ValueError(f"splits {a} and {b} share {len(ids_a & ids_b)} ids / {len(paths_a & paths_b)} images")


def summarize(probs_list: list[tuple[float, float, float]]) -> dict:
    """Counts and reference numbers for one attribute on one split."""
    n = len(probs_list)
    if n == 0:
        return {"n_items": 0}
    majorities = [labels.unique_majority(p) for p in probs_list]
    unique = [m for m in majorities if m is not None]
    position = Counter(unique)
    return {
        "n_items": n,
        "n_unique_majority": len(unique),
        "human_reference": round(sum(map(labels.human_reference, probs_list)) / n, 4),
        "oracle_agreement": round(sum(map(labels.oracle_agreement, probs_list)) / n, 4),
        "mean_vote_share_by_position": [round(sum(p[k] for p in probs_list) / n, 4) for k in range(3)],
        "majority_position_share": [round(position[k] / len(unique), 4) for k in range(3)] if unique else None,
        "vote_denominators": dict(sorted(Counter(map(labels.vote_denominator, probs_list)).items())),
    }


def conflicts(triplets: list[labels.Triplet], mapping: dict[str, list[str]], keys: list[str]) -> dict:
    """For each attribute pair: triplets where both have a unique majority, and how many disagree."""
    result = {}
    for a, b in itertools.combinations(keys, 2):
        shared = disagree = 0
        for t in triplets:
            pa, pb = labels.attribute_probs(t, mapping[a]), labels.attribute_probs(t, mapping[b])
            if pa is None or pb is None:
                continue
            ma, mb = labels.unique_majority(pa), labels.unique_majority(pb)
            if ma is None or mb is None:
                continue
            shared += 1
            disagree += ma != mb
        result[f"{a}|{b}"] = {"shared_unique_majority": shared, "conflicts": disagree}
    return result


def keyword_audit(triplets: list[labels.Triplet], pattern: str, top: int = 25) -> dict:
    """Factor names matching a regex (used to scope the gated shape experiment, E8)."""
    regex = re.compile(pattern)
    names = Counter(n for t in triplets for n in t.factors if regex.search(n))
    return {
        "pattern": pattern,
        "n_distinct_names": len(names),
        "n_items": sum(names.values()),
        "n_triplets": sum(any(regex.search(n) for n in t.factors) for t in triplets),
        "top_names": names.most_common(top),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder with {train,val,test}_split.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="where label_audit.json is written")
    args = parser.parse_args()

    files = {s: args.data_dir / f"{s}_split.jsonl" for s in ("train", "val", "test")}
    official = {s: labels.load_split(f) for s, f in files.items()}
    check_disjoint(official)
    mapping = labels.load_attribute_map(ATTRIBUTES_FILE)

    # Freeze (or verify) our split.
    splits = build_splits(official)
    split_record = {
        "description": "train = official train minus a 10% hash holdout; val = holdout + official val; test = official test",
        "val_fraction": VAL_FRACTION,
        "val_salt": VAL_SALT,
        "source_md5": {s: md5(f) for s, f in files.items()},
        "counts": {s: len(ids) for s, ids in splits.items()},
        "splits": splits,
    }
    if SPLITS_FILE.exists():
        existing = json.loads(SPLITS_FILE.read_text())
        if existing != split_record:
            raise SystemExit(f"{SPLITS_FILE} differs from what these label files produce. "
                             "Check source_md5; delete the file only if the change is intended.")
        print(f"Verified existing {SPLITS_FILE.name}")
    else:
        SPLITS_FILE.write_text(json.dumps(split_record, indent=1) + "\n")
        print(f"Wrote {SPLITS_FILE}")

    # Audit on our splits.
    by_id = {t.triplet_id: t for ts in official.values() for t in ts}
    ours = {s: [by_id[i] for i in ids] for s, ids in splits.items()}
    keys = [k for k in mapping if k != "overall"]

    all_test_items = [p for t in official["test"] for p in t.factors.values()]
    audit = {
        "source_md5": split_record["source_md5"],
        "official_counts": {s: len(ts) for s, ts in official.items()},
        "our_counts": split_record["counts"],
        "uncertain_items_dropped": {s: sum(t.n_uncertain for t in ts) for s, ts in official.items()},
        "distinct_factor_names_train": len({n for t in official["train"] for n in t.factors}),
        "sanity_check_tpips_human_consensus": {
            "test_items_all_factors": len(all_test_items),
            "human_reference": round(sum(map(labels.human_reference, all_test_items)) / len(all_test_items), 4),
            "paper_reports": {"items": 20782, "human_consensus": 0.675},
        },
        "attributes": {
            key: {s: summarize([p for t in ours[s] if (p := labels.attribute_probs(t, names)) is not None])
                  for s in splits}
            for key, names in mapping.items()
        },
        "conflicts": {s: conflicts(ours[s], mapping, keys) for s in splits},
        "shape_audit_train": keyword_audit(ours["train"], r"\bshapes?\b"),
        "texture_audit_train": keyword_audit(ours["train"], r"\btextures?\b"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "label_audit.json"
    out_file.write_text(json.dumps(audit, indent=1) + "\n")

    # Human-readable summary.
    check = audit["sanity_check_tpips_human_consensus"]
    print(f"\nSplits (ours): {split_record['counts']}")
    print(f"TPIPS check: {check['test_items_all_factors']} test items, human reference "
          f"{check['human_reference']:.3f} (paper: 20782 items, 0.675)")
    print(f"\n{'attribute':20s} {'split':5s} {'items':>6s} {'uniq':>6s} {'human':>6s} {'oracle':>6s}  majority position share")
    for key, per_split in audit["attributes"].items():
        for s, row in per_split.items():
            print(f"{key:20s} {s:5s} {row['n_items']:6d} {row['n_unique_majority']:6d} "
                  f"{row['human_reference']:6.3f} {row['oracle_agreement']:6.3f}  {row['majority_position_share']}")
    print("\nConflict triplets (test):")
    for pair, row in audit["conflicts"]["test"].items():
        print(f"  {pair:42s} {row['conflicts']:4d} of {row['shared_unique_majority']}")
    shape = audit["shape_audit_train"]
    print(f"\nShape labels (train): {shape['n_items']} items, {shape['n_distinct_names']} names, "
          f"{shape['n_triplets']} triplets")
    print(f"\nWrote {out_file}")


if __name__ == "__main__":
    main()
