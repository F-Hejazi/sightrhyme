"""E7 step 1: build a labelled real-image gallery from Open Images (validation split) and extract its features.

Why Open Images: real photographs with human-verified image-level labels, which
let us measure whether attribute retrieval crosses semantic categories (RQ4).

What it does
  1. Downloads three Open Images metadata CSVs (labels, class names, image info).
  2. Keeps images with no rotation flag and at least one human-verified positive label,
     samples --n of them with a fixed seed (decided before looking at any image).
  3. Downloads each image, center-crops it to a square (TPIPS training images are
     square; a crop keeps real pixels, unlike padding), resizes to --size px, saves JPEG.
  4. Extracts the same DINOv2 + handcrafted features as T4 for every gallery image.
  5. Saves the TPIPS training-set standardization statistics, so the heads see
     gallery features exactly as they saw training features.

Resumable: images already on disk are skipped. Licenses and authors are kept for attribution.

Usage
  python scripts/build_gallery.py --n 3000
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import paths  # noqa: E402

META_URLS = {
    "labels.csv": "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
    "classes.csv": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv",
    "images.csv": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"  # public bucket used by Open Images' downloader


def fetch_bytes(url: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def download_metadata(meta_dir: Path) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    for name, url in META_URLS.items():
        target = meta_dir / name
        if not target.exists():
            print(f"downloading {name} ...", flush=True)
            tmp = target.with_suffix(".part")
            tmp.write_bytes(fetch_bytes(url, timeout=300))
            tmp.rename(target)  # only a complete file gets the final name


def read_class_names(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if rows and not rows[0][0].startswith("/m/") and not rows[0][0].startswith("/g/"):
        rows = rows[1:]  # header present
    return {r[0]: r[1] for r in rows if len(r) >= 2}


def candidate_images(meta_dir: Path) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """image id -> positive label names, and image id -> license/attribution info (rotation 0 only)."""
    names = read_class_names(meta_dir / "classes.csv")
    positives: dict[str, set[str]] = {}
    with (meta_dir / "labels.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["Confidence"].strip() in ("1", "1.0"):
                positives.setdefault(row["ImageID"], set()).add(names.get(row["LabelName"], row["LabelName"]))
    info = {}
    with (meta_dir / "images.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rotation = row.get("Rotation", "").strip()
            if rotation not in ("0", "0.0") or row["ImageID"] not in positives:
                continue  # unknown or non-zero rotation: skip rather than risk a sideways image
            info[row["ImageID"]] = {k: row.get(k, "") for k in
                                    ("OriginalURL", "OriginalLandingURL", "License", "Author", "Title")}
    labels = {i: sorted(positives[i]) for i in info}
    return labels, info


def square_crop(data: bytes, size: int):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        return img.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def download_one(image_id: str, image_dir: Path, size: int) -> bool:
    target = image_dir / f"{image_id}.jpg"
    if target.exists():
        return True
    try:
        img = square_crop(fetch_bytes(IMAGE_URL.format(image_id)), size)
    except Exception:  # network error, missing object, undecodable file: skip this image
        return False
    tmp = target.with_suffix(".part")
    img.save(tmp, format="JPEG", quality=92)
    tmp.rename(target)
    return True


def extract_features(gallery_dir: Path, ids: list[str], batch_size: int) -> dict:
    """Same features as T4 for every gallery image (CPU works: ~3,000 images in a few minutes)."""
    import torch
    from PIL import Image

    from sightrhyme import features

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, revision = features.load_backbone(device)
    n = len(ids)
    arrays = {"cls": np.zeros((n, 4, 384), np.float16), "patch_mean": np.zeros((n, 4, 384), np.float16),
              "patch_std": np.zeros((n, 4, 384), np.float16), "cls_final": np.zeros((n, 384), np.float16),
              "handcrafted": np.zeros((n, len(features.HANDCRAFTED_NAMES)), np.float32)}
    start = time.time()
    for begin in range(0, n, batch_size):
        chunk = ids[begin:begin + batch_size]
        images = []
        for i in chunk:
            with Image.open(gallery_dir / "images" / f"{i}.jpg") as img:
                images.append(img.convert("RGB"))
        batch = torch.stack([features.to_model_input(img) for img in images]).to(device)
        out = features.dino_features(model, batch)
        for key, value in out.items():
            arrays[key][begin:begin + len(chunk)] = value
        arrays["handcrafted"][begin:begin + len(chunk)] = np.stack([features.handcrafted(img) for img in images])
        print(f"  features {begin + len(chunk)}/{n} ({(begin + len(chunk)) / (time.time() - start):.1f} img/s)", flush=True)
    feature_dir = gallery_dir / "features"
    feature_dir.mkdir(exist_ok=True)
    for key, value in arrays.items():
        np.save(feature_dir / f"{key}.npy", value)
    (feature_dir / "names.json").write_text(json.dumps(ids) + "\n")
    meta = {"model": features.MODEL_NAME, "model_revision": revision, "layers": list(features.LAYERS),
            "image_size": features.IMAGE_SIZE, "handcrafted_names": features.HANDCRAFTED_NAMES,
            "preprocessing": "center square crop of the original, resize, then the T4 pipeline", "n_images": n}
    (feature_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")  # written last: marks completion
    return meta


def save_standardization(gallery_dir: Path, tpips_features: Path) -> None:
    """Mean/std of each feature set over TPIPS training images: heads must see gallery inputs on the same scale."""
    from sightrhyme import data

    cache = data.load_feature_cache(tpips_features)
    rows = data.train_image_rows(cache)
    stats = {}
    for fs in ("F1", "F2", "F3"):
        matrix = data.feature_matrix(cache, fs)[rows]
        stats[f"{fs}_mean"], stats[f"{fs}_std"] = matrix.mean(0), matrix.std(0)
    np.savez(gallery_dir / "standardization.npz", **stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=paths.DRIVE_DIR / "gallery")
    parser.add_argument("--tpips-features", type=Path, default=paths.FEATURES_DIR / "dinov2_vits14_224")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--meta-dir", type=Path, default=Path("/content/openimages_meta"),
                        help="where the Open Images CSVs are cached (local disk, re-downloadable)")
    args = parser.parse_args()

    meta_dir = args.meta_dir
    download_metadata(meta_dir)
    labels, info = candidate_images(meta_dir)
    print(f"candidates: {len(labels)} validation images with rotation 0 and >=1 verified label")

    # Fixed-seed sample, decided before any image is seen. 20% extra covers failed downloads.
    pool = sorted(labels)
    order = np.random.default_rng(args.seed).permutation(len(pool))
    sampled = [pool[i] for i in order[: int(args.n * 1.2)]]
    image_dir = args.out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ThreadPoolExecutor(args.threads) as executor:
        ok = list(executor.map(lambda i: download_one(i, image_dir, args.size), sampled))
    kept = [i for i, good in zip(sampled, ok) if good][: args.n]
    print(f"downloaded {sum(ok)}/{len(sampled)} in {time.time() - start:.0f}s; keeping the first {len(kept)} in sample order")
    if len(kept) < args.n:
        print(f"WARNING: only {len(kept)} images available (asked for {args.n})")

    gallery = [{"id": i, "labels": labels[i], **info[i]} for i in kept]
    (args.out_dir / "gallery.json").write_text(json.dumps(
        {"source": "Open Images V7 validation split", "seed": args.seed, "size": args.size,
         "n_requested": args.n, "n_sampled": len(sampled), "n_downloaded": int(sum(ok)), "images": gallery},
        indent=1) + "\n")
    extract_features(args.out_dir, kept, args.batch_size)
    save_standardization(args.out_dir, args.tpips_features)
    print(f"\nGallery ready: {len(kept)} images -> {args.out_dir}")


if __name__ == "__main__":
    main()
