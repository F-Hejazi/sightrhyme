"""T4: extract frozen DINOv2 features + handcrafted descriptors for every TPIPS image.

Run a small benchmark first (--limit 512) to measure speed, then the full pass.

Outputs (in --out-dir; meta.json is written last and marks a complete run)
  cls.npy, patch_mean.npy, patch_std.npy   (N, 4, 384) float16, blocks 3/6/9/12
  cls_final.npy                            (N, 384)    float16, standard DINOv2 embedding
  handcrafted.npy                          (N, 519)    float32
  names.json                               image file name for each row
  meta.json                                model, settings, versions, timing

Usage
  python scripts/extract_features.py --data-dir /content/tpips --limit 512     # benchmark
  python scripts/extract_features.py --data-dir /content/tpips                 # full run
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import features, images, paths  # noqa: E402

FLOAT16_ARRAYS = ("cls", "patch_mean", "patch_std", "cls_final")


def git_commit() -> str:
    result = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def load_records(index_path: Path, data_dir: Path) -> list[images.ImageRecord]:
    index = json.loads(index_path.read_text())
    for shard, size in index["shards"].items():
        actual = (data_dir / shard).stat().st_size
        if actual != size:
            raise SystemExit(f"{shard} is {actual} bytes but was {size} when indexed; re-run index_images.py")
    records = [images.from_dict(r) for r in index["images"]]
    return sorted(records, key=lambda r: (r.shard, r.offset))  # sequential disk reads


def sanity_check(names: list[str], cls_final: np.ndarray) -> dict:
    """Images in a triplet show the same scene, so they should be far more similar than random pairs."""
    row = {n: i for i, n in enumerate(names)}
    test_ids = json.loads((REPO_ROOT / "configs" / "splits.json").read_text())["splits"]["test"]
    triplets = [[row[f"{t}_{k}.png"] for k in range(3)] for t in test_ids if all(f"{t}_{k}.png" in row for k in range(3))]
    if len(triplets) < 100:
        return {"skipped": f"only {len(triplets)} complete test triplets extracted"}
    emb = cls_final.astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    tri = np.array(triplets)
    within = np.mean([(emb[tri[:, a]] * emb[tri[:, b]]).sum(1).mean() for a, b in ((0, 1), (0, 2), (1, 2))])
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(emb), 5000), rng.integers(0, len(emb), 5000)
    keep = i != j
    random_pairs = float((emb[i[keep]] * emb[j[keep]]).sum(1).mean())
    return {"test_triplets": len(triplets), "mean_cosine_within_triplet": round(float(within), 4),
            "mean_cosine_random_pairs": round(random_pairs, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=paths.IMAGE_INDEX)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: <features dir>/dinov2_vits14_224 (or ..._benchmark with --limit)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (benchmark)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2, help="decoding processes; Colab has 2 CPU cores")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = "dinov2_vits14_224" + ("_benchmark" if args.limit else "")
    out_dir = args.out_dir or paths.FEATURES_DIR / run_name
    if (out_dir / "meta.json").exists():
        raise SystemExit(f"{out_dir} already holds a complete run; delete it first to re-extract")

    records = load_records(args.index, args.data_dir)
    if args.limit:
        records = records[: args.limit]
    n = len(records)
    print(f"{n} images | device {device} | batch {args.batch_size} | workers {args.workers}")

    model, revision = features.load_backbone(device)
    loader = torch.utils.data.DataLoader(
        features.TarImageDataset(args.data_dir, records), batch_size=args.batch_size,
        num_workers=args.workers, pin_memory=(device == "cuda"), shuffle=False)

    dims = model.config.hidden_size
    arrays = {
        "cls": np.zeros((n, len(features.LAYERS), dims), np.float16),
        "patch_mean": np.zeros((n, len(features.LAYERS), dims), np.float16),
        "patch_std": np.zeros((n, len(features.LAYERS), dims), np.float16),
        "cls_final": np.zeros((n, dims), np.float16),
        "handcrafted": np.zeros((n, len(features.HANDCRAFTED_NAMES)), np.float32),
    }
    filled = np.zeros(n, bool)

    start = time.time()
    for step, (idx, pixels, hand) in enumerate(loader, start=1):
        out = features.dino_features(model, pixels.to(device, non_blocking=True))
        idx = idx.numpy()
        for key, value in out.items():
            if not np.isfinite(value).all():
                raise RuntimeError(f"non-finite values in {key} for batch {step}")
            arrays[key][idx] = value  # float32 -> float16 here
        arrays["handcrafted"][idx] = hand.numpy()
        filled[idx] = True
        if step % 20 == 0 or filled.all():
            done, elapsed = int(filled.sum()), time.time() - start
            print(f"  {done:6d}/{n} images | {done / elapsed:6.1f} img/s | ETA {(n - done) / (done / elapsed) / 60:5.1f} min",
                  flush=True)
    elapsed = time.time() - start
    if not filled.all():
        raise RuntimeError(f"{(~filled).sum()} images were never processed")
    for key in FLOAT16_ARRAYS:
        if not np.isfinite(arrays[key]).all():
            raise RuntimeError(f"{key} overflowed float16")

    names = [r.name for r in records]
    meta = {
        "model": features.MODEL_NAME, "model_revision": revision, "layers": list(features.LAYERS),
        "image_size": features.IMAGE_SIZE, "preprocessing": "full-frame bicubic resize to 224, ImageNet normalization, no crop",
        "n_images": n, "handcrafted_names": features.HANDCRAFTED_NAMES,
        "seconds": round(elapsed, 1), "images_per_second": round(n / elapsed, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu",
        "batch_size": args.batch_size, "workers": args.workers, "git_commit": git_commit(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__},
        "sanity_check": sanity_check(names, arrays["cls_final"]),
    }
    try:
        import transformers
        meta["versions"]["transformers"] = transformers.__version__
    except ImportError:
        pass

    # Write to fast local disk first, then copy to Drive; meta.json last marks completion.
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for key, value in arrays.items():
            np.save(Path(tmp) / f"{key}.npy", value)
            shutil.copy(Path(tmp) / f"{key}.npy", out_dir / f"{key}.npy")
    (out_dir / "names.json").write_text(json.dumps(names) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    print(f"\nDone in {elapsed / 60:.1f} min ({meta['images_per_second']} img/s) -> {out_dir}")
    print(f"Sanity check: {meta['sanity_check']}")


if __name__ == "__main__":
    main()
