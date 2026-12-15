"""SightRhyme demo: pick or upload an image, choose a visual property, browse the gallery ranked by it.

Run in Colab (prints a public link):
  python demo/app.py --share
Locally:
  python demo/app.py --gallery <gallery dir> --heads-dir <results/heads>

Uploaded images are center-cropped to a square and passed through DINOv2 (CPU is fine,
about a second per image). Gallery features and head embeddings are precomputed at startup.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import features, paths, retrieval  # noqa: E402

K = 8


class Engine:
    def __init__(self, gallery_dir: Path, heads_dir: Path, seed: int = 0):
        self.gallery = retrieval.load_gallery(gallery_dir)
        self.stats = np.load(Path(gallery_dir) / "standardization.npz")
        self.f1 = retrieval.unit(retrieval.standardized(self.gallery, "F1"))
        f3 = retrieval.standardized(self.gallery, "F3")
        self.heads, self.emb = {}, {}
        for name in retrieval.HEAD_LABELS:
            path = retrieval.head_paths(heads_dir, "F3", name)[seed]
            self.heads[name] = retrieval.load_head(path)
            self.emb[name] = retrieval.unit(retrieval.embed(self.heads[name], f3))
        self.backbone = None  # loaded on the first upload

    def query_vectors(self, image):
        """Standardized F1 and F3 vectors for an uploaded PIL image (same pipeline as training)."""
        if self.backbone is None:
            self.backbone, _ = features.load_backbone("cuda" if torch.cuda.is_available() else "cpu")
        img = image.convert("RGB")
        side = min(img.size)
        left, top = (img.size[0] - side) // 2, (img.size[1] - side) // 2
        img = img.crop((left, top, left + side, top + side))
        device = next(self.backbone.parameters()).device
        out = features.dino_features(self.backbone, features.to_model_input(img)[None].to(device))
        f1 = out["cls_final"][0]
        f3 = np.concatenate([out[k].reshape(-1) for k in ("cls", "patch_mean", "patch_std")])
        f1 = (f1 - self.stats["F1_mean"]) / np.maximum(self.stats["F1_std"], 1e-6)
        f3 = (f3 - self.stats["F3_mean"]) / np.maximum(self.stats["F3_std"], 1e-6)
        return f1 / np.linalg.norm(f1), f3.astype(np.float32)

    def search(self, head_name: str, diversity: float, gallery_index: int | None = None, image=None):
        if gallery_index is not None:
            sem_q, att_q, exclude = self.f1[gallery_index], self.emb[head_name][gallery_index], gallery_index
        else:
            sem_q, f3 = self.query_vectors(image)
            att_q = retrieval.unit(retrieval.embed(self.heads[head_name], f3[None]))[0]
            exclude = None
        top, _ = retrieval.rank(att_q, self.emb[head_name], K, sem_q, self.f1, diversity, exclude)
        results = []
        for i in top:
            info = self.gallery.info[i]
            caption = f"{', '.join(self.gallery.labels[i][:3])} | by {info.get('Author') or 'unknown'}"
            results.append((str(self.gallery.image_path(i)), caption))
        return results


def build_ui(engine: Engine):
    import gradio as gr

    names = list(retrieval.HEAD_LABELS)
    examples = [int(i) for i in np.random.default_rng(1).choice(len(engine.gallery.ids), 24, replace=False)]

    def run(property_label, diversity, uploaded, picked):
        head = names[list(retrieval.HEAD_LABELS.values()).index(property_label)]
        if uploaded is not None:
            return engine.search(head, diversity, image=uploaded), uploaded
        index = examples[picked] if picked is not None else examples[0]
        return engine.search(head, diversity, gallery_index=index), str(engine.gallery.image_path(index))

    with gr.Blocks(title="SightRhyme") as app:
        gr.Markdown("# SightRhyme\nFind images that resemble yours in one visual property, "
                    "not in what they depict. Raise *favor different subjects* to push results away from your image's content.")
        with gr.Row():
            with gr.Column(scale=1):
                uploaded = gr.Image(type="pil", label="Upload an image (optional)")
                picked = gr.Dropdown(choices=[(f"Gallery example {n + 1}", n) for n in range(len(examples))],
                                     value=0, label="...or pick a gallery example")
                prop = gr.Radio(list(retrieval.HEAD_LABELS.values()), value="Lighting warmth", label="Visual property")
                diversity = gr.Slider(0, 1, value=0.3, step=0.1, label="Favor different subjects")
                go = gr.Button("Search", variant="primary")
                query_view = gr.Image(label="Query", interactive=False)
            with gr.Column(scale=3):
                results = gr.Gallery(label="Most similar in this property", columns=4, height="auto")
        gr.Markdown("Gallery: Open Images V7 validation photos (CC BY 2.0 unless stated), center-cropped. "
                    "Model: frozen DINOv2 ViT-S/14 + attribute heads trained on TPIPS judgments.")
        go.click(run, [prop, diversity, uploaded, picked], [results, query_view])
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", type=Path, default=paths.DRIVE_DIR / "gallery")
    parser.add_argument("--heads-dir", type=Path, default=paths.RESULTS_DIR / "heads")
    parser.add_argument("--share", action="store_true", help="public link (needed in Colab)")
    args = parser.parse_args()
    engine = Engine(args.gallery, args.heads_dir)
    build_ui(engine).launch(share=args.share, allowed_paths=[str(args.gallery)])


if __name__ == "__main__":
    main()
