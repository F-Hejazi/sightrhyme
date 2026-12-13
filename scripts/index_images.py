"""T3: index every image inside the TPIPS tar shards and check coverage against our splits.

Outputs
  <index>                        image name -> (shard, byte offset, size); used by feature extraction
  <report-dir>/image_audit.json  coverage per split, missing/extra/duplicate images, image sizes

Usage
  python scripts/index_images.py --data-dir /content/tpips \
      --index /content/drive/MyDrive/sightrhyme/image_index.json \
      --report-dir /content/drive/MyDrive/sightrhyme/results
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import images  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True, help="where to write the image index (JSON)")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=REPO_ROOT / "configs" / "splits.json")
    args = parser.parse_args()

    shard_paths = sorted(args.data_dir.glob("images-*.tar"))
    if not shard_paths:
        raise SystemExit(f"no images-*.tar files in {args.data_dir}")

    # 1. Scan every shard once.
    by_name: dict[str, images.ImageRecord] = {}
    duplicates, non_image_members = [], []
    for shard in shard_paths:
        start = time.time()
        records, other = images.scan_shard(shard)
        non_image_members += [f"{shard.name}:{m}" for m in other]
        for rec in records:
            if rec.name in by_name:
                duplicates.append({"name": rec.name, "first": by_name[rec.name].shard, "again": rec.shard,
                                   "same_size": by_name[rec.name].size == rec.size})
            else:
                by_name[rec.name] = rec
        print(f"{shard.name}: {len(records):6d} images, {len(other)} other members, {time.time() - start:5.1f}s")

    conflicting = [d for d in duplicates if not d["same_size"]]
    if conflicting:
        raise SystemExit(f"{len(conflicting)} images appear in several shards with different sizes, e.g. {conflicting[:3]}")

    # 2. Coverage against our splits.
    split_ids = json.loads(args.splits.read_text())["splits"]
    needed = {f"{tid}_{k}.png" for ids in split_ids.values() for tid in ids for k in range(3)}
    coverage = {}
    for split, ids in split_ids.items():
        present = Counter(sum(f"{tid}_{k}.png" in by_name for k in range(3)) for tid in ids)
        coverage[split] = {"triplets": len(ids), "complete": present[3],
                           "partial": present[1] + present[2], "no_images": present[0]}
    missing = sorted(needed - by_name.keys())
    extra = sorted(by_name.keys() - needed)

    # 3. Read each needed image's PNG header (24 bytes, no decoding): validity and dimensions.
    dims, invalid = Counter(), []
    per_shard = defaultdict(list)
    for name in needed & by_name.keys():
        per_shard[by_name[name].shard].append(by_name[name])
    for shard, recs in per_shard.items():
        with open(args.data_dir / shard, "rb") as handle:
            for rec in sorted(recs, key=lambda r: r.offset):  # sequential reads are fastest
                handle.seek(rec.offset)
                try:
                    dims[images.png_dimensions(handle.read(24))] += 1
                except ValueError:
                    invalid.append(rec.name)
    sizes = [by_name[n].size for n in needed & by_name.keys()]

    # 4. Save.
    args.index.parent.mkdir(parents=True, exist_ok=True)
    index = {
        "shards": {p.name: p.stat().st_size for p in shard_paths},  # lets later steps detect a changed shard
        "images": [images.to_dict(by_name[n]) for n in sorted(by_name)],
    }
    args.index.write_text(json.dumps(index) + "\n")

    report = {
        "n_shards": len(shard_paths),
        "n_images_in_shards": len(by_name),
        "n_images_needed": len(needed),
        "coverage": coverage,
        "missing_images": missing,
        "extra_images_not_in_splits": len(extra),
        "duplicates": duplicates,
        "non_image_members": non_image_members[:50],
        "n_non_image_members": len(non_image_members),
        "invalid_png_headers": invalid,
        "dimensions": {f"{w}x{h}": n for (w, h), n in dims.most_common()},
        "file_size_bytes": {"min": min(sizes), "median": int(statistics.median(sizes)), "max": max(sizes)}
        if sizes else None,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "image_audit.json").write_text(json.dumps(report, indent=1) + "\n")

    print(f"\nImages in shards: {len(by_name)} | needed by our splits: {len(needed)} | "
          f"missing: {len(missing)} | extra: {len(extra)} | duplicates: {len(duplicates)}")
    for split, row in coverage.items():
        print(f"  {split:5s}: {row['complete']}/{row['triplets']} triplets complete, "
              f"{row['partial']} partial, {row['no_images']} with no images")
    print(f"Invalid PNG headers: {len(invalid)} | non-image members: {len(non_image_members)}")
    print(f"Dimensions (top 5): {dict(list(report['dimensions'].items())[:5])}")
    print(f"File sizes: {report['file_size_bytes']}")
    print(f"\nWrote {args.index} and {args.report_dir / 'image_audit.json'}")


if __name__ == "__main__":
    main()
