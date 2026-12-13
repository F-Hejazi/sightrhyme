"""E7 step 2: do the heads keep their attribute preference on unrelated real photos? (RQ4, exploratory)

Every gallery image is used once as a query (leave-one-out) against the other images.
For the top-10 results of each method we measure:
  semantic overlap   Jaccard overlap of human-verified Open Images labels with the query
                     (lower = results come from different categories)
  attribute proxies  absolute difference to the query in handcrafted descriptors
                     (Lab b* for warmth, HSV S for saturation, Lab L for brightness,
                     half-image brightness differences for light direction), reported as a
                     ratio to random pairs (below 1 = results share the query's property)
Methods: random, raw DINOv2 embedding (F1, mostly semantic), the F3 overall-only and pooled
heads, and the four attribute heads, each with diversity reranking 0 and 0.3 (score minus
0.3 x F1 similarity, as in TPIPS). Proxies are crude and not human judgments.

Also saves a qualitative figure for 4 queries drawn with a fixed seed before viewing results,
with a credits file for every image shown.

Usage
  python scripts/gallery_retrieval.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import evaluation, paths, retrieval  # noqa: E402

K = 10
PROXIES = {"warmth_b": ["lab_b_mean"], "saturation_S": ["hsv_S_mean"], "brightness_L": ["lab_L_mean"],
           "light_direction": ["lum_right_minus_left", "lum_bottom_minus_top"]}
HEADS = ["overall", "pooled", "specific:camera_distance", "specific:lighting_warmth",
         "specific:lighting_direction", "specific:color_saturation"]


def label_jaccard(labels: list[list[str]]) -> np.ndarray:
    vocab = {name: i for i, name in enumerate(sorted({n for ls in labels for n in ls}))}
    onehot = np.zeros((len(labels), len(vocab)), np.float32)
    for row, ls in enumerate(labels):
        onehot[row, [vocab[n] for n in ls]] = 1
    inter = onehot @ onehot.T
    sizes = onehot.sum(1)
    return inter / np.maximum(sizes[:, None] + sizes[None, :] - inter, 1)


def top_k(similarity: np.ndarray, k: int) -> np.ndarray:
    sim = similarity.copy()
    np.fill_diagonal(sim, -np.inf)  # never retrieve the query itself
    top = np.argpartition(-sim, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sim, top, 1), axis=1)
    return np.take_along_axis(top, order, 1)


def describe(top: np.ndarray, jaccard: np.ndarray, proxies: dict[str, np.ndarray]) -> dict:
    rows = np.arange(len(top))[:, None]
    per_query_j = jaccard[rows, top].mean(1)
    out = {"label_jaccard": per_query_j, "shares_a_label": (jaccard[rows, top] > 0).mean(1)}
    for name, values in proxies.items():
        out[f"diff_{name}"] = np.linalg.norm(values[top] - values[:, None], axis=-1).mean(1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gallery", type=Path, default=paths.DRIVE_DIR / "gallery")
    parser.add_argument("--heads-dir", type=Path, default=paths.RESULTS_DIR / "heads")
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR / "gallery")
    parser.add_argument("--diversity", type=float, nargs="+", default=[0.0, 0.3])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gallery = retrieval.load_gallery(args.gallery)
    n = len(gallery.ids)
    jaccard = label_jaccard(gallery.labels)
    names = gallery.cache.meta["handcrafted_names"]
    hand = np.asarray(gallery.cache.array("handcrafted"), np.float64)
    proxies = {k: hand[:, [names.index(c) for c in cols]] for k, cols in PROXIES.items()}
    f1 = retrieval.unit(retrieval.standardized(gallery, "F1"))
    f3 = retrieval.standardized(gallery, "F3")
    semantic_sim = f1 @ f1.T

    # Random-pair expectations: the reference every ratio is computed against.
    off = ~np.eye(n, dtype=bool)
    random_ref = {"label_jaccard": float(jaccard[off].mean()), "shares_a_label": float((jaccard[off] > 0).mean())}
    for name, values in proxies.items():
        diffs = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=-1)
        random_ref[f"diff_{name}"] = float(diffs[off].mean())

    results = {"n_images": n, "k": K, "random": random_ref, "methods": {}}
    per_query = {}
    per_query["F1_raw"] = describe(top_k(semantic_sim, K), jaccard, proxies)
    embeddings = {}
    for head_name in HEADS:
        embeddings[head_name] = [retrieval.unit(retrieval.embed(retrieval.load_head(p), f3))
                                 for p in retrieval.head_paths(args.heads_dir, "F3", head_name)]
        for lam in args.diversity:
            seeds = [describe(top_k(e @ e.T - lam * semantic_sim, K), jaccard, proxies) for e in embeddings[head_name]]
            per_query[f"{head_name} | div {lam:g}"] = {m: np.mean([s[m] for s in seeds], axis=0) for m in seeds[0]}

    for method, metrics in per_query.items():
        row = {}
        for m, values in metrics.items():
            ci = evaluation.mean_ci(values, n_boot=2000)
            row[m] = {"mean": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                      "ratio_to_random": ci["mean"] / random_ref[m] if random_ref[m] else None}
        results["methods"][method] = row
    (args.out_dir / "retrieval_metrics.json").write_text(json.dumps(results, indent=1) + "\n")

    cols = ["label_jaccard", "diff_warmth_b", "diff_saturation_S", "diff_brightness_L", "diff_light_direction"]
    print(f"{n} gallery images, top-{K}. Values are ratios to random pairs (1.00 = no better than random).")
    print(f"Random-pair label Jaccard: {random_ref['label_jaccard']:.3f}\n")
    print(f"{'method':46s}" + "".join(f"{c.replace('diff_', 'Δ'):>18s}" for c in cols))
    for method, row in results["methods"].items():
        print(f"{method:46s}" + "".join(f"{row[c]['ratio_to_random']:>18.2f}" for c in cols))
    save_figure(gallery, embeddings, semantic_sim, args.out_dir)
    print(f"\nWrote {args.out_dir / 'retrieval_metrics.json'}, examples figure and credits")


def save_figure(gallery, embeddings, semantic_sim, out_dir: Path, n_queries: int = 4, k: int = 3) -> None:
    """Queries drawn with a fixed seed BEFORE looking at any result, so the figure is not cherry-picked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    queries = np.random.default_rng(1).choice(len(gallery.ids), n_queries, replace=False)
    columns = [("DINOv2 embedding", semantic_sim, 0.0),
               ("Warmth head", None, "specific:lighting_warmth"),
               ("Camera-distance head", None, "specific:camera_distance")]
    fig, axes = plt.subplots(n_queries, 1 + k * len(columns), figsize=(2 * (1 + k * len(columns)), 2.2 * n_queries))
    shown = set()
    for r, q in enumerate(queries):
        row_images = [(q, "query")]
        for title, sim, head in columns:
            if head:
                e = embeddings[head][0]
                sim = e @ e.T - 0.3 * semantic_sim
            scores = sim[q].copy()
            scores[q] = -np.inf
            for rank_i, j in enumerate(np.argsort(-scores)[:k]):
                row_images.append((j, title if rank_i == 0 else ""))
        for c, (idx, title) in enumerate(row_images):
            ax = axes[r, c]
            ax.imshow(Image.open(gallery.image_path(idx)))
            ax.set_xticks([]), ax.set_yticks([])
            label = ", ".join(gallery.labels[idx][:2])
            ax.set_xlabel(label[:24], fontsize=7)
            if r == 0 and title:
                ax.set_title(title, fontsize=9, loc="left")
            shown.add(int(idx))
    fig.tight_layout()
    fig.savefig(out_dir / "gallery_examples.png", dpi=130)
    plt.close(fig)
    credits = [f"{gallery.ids[i]}: \"{gallery.info[i].get('Title', '')}\" by {gallery.info[i].get('Author', 'unknown')}, "
               f"{gallery.info[i].get('License', '')} ({gallery.info[i].get('OriginalLandingURL', '')})" for i in sorted(shown)]
    (out_dir / "gallery_examples_credits.txt").write_text(
        "Images from Open Images V7 (center-cropped and resized).\n" + "\n".join(credits) + "\n")


if __name__ == "__main__":
    main()
