"""Tests for sightrhyme.features and scripts/extract_features.py.

The real DINOv2 weights are downloaded in Colab; here we use a randomly
initialised model with the same architecture, which is enough to check shapes,
token bookkeeping and the whole extraction pipeline.
"""

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import features  # noqa: E402

transformers = pytest.importorskip("transformers")


def small_dinov2():
    """Same architecture as facebook/dinov2-small, random weights."""
    config = transformers.Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                                       intermediate_size=1536, patch_size=14, image_size=518)
    torch.manual_seed(0)
    return transformers.Dinov2Model(config).eval()


def solid(color, size=512):
    return Image.new("RGB", (size, size), color)


def test_model_input_keeps_full_frame():
    img = Image.new("RGB", (512, 512), (0, 0, 0))
    img.paste((255, 255, 255), (0, 0, 8, 512))  # thin white strip on the left edge
    x = features.to_model_input(img)
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert x[0, :, 0].mean() > 1.5  # the edge survives (a center crop would remove it)
    with pytest.raises(ValueError):
        features.to_model_input(Image.new("RGB", (512, 384)))


def test_handcrafted_responds_to_the_right_property():
    warm, cool = features.handcrafted(solid((230, 150, 60))), features.handcrafted(solid((60, 120, 230)))
    names = features.HANDCRAFTED_NAMES
    b, s = names.index("lab_b_mean"), names.index("hsv_S_mean")
    assert len(warm) == len(names) == 519
    assert warm[b] > 0 > cool[b]                               # warm is yellow, cool is blue
    assert features.handcrafted(solid((128, 128, 128)))[s] == 0  # grey has no saturation
    lit_right = Image.new("RGB", (512, 512), (20, 20, 20))
    lit_right.paste((240, 240, 240), (256, 0, 512, 512))
    assert features.handcrafted(lit_right)[names.index("lum_right_minus_left")] > 100
    assert np.isclose(warm[7:].sum(), 1.0)                     # histogram is normalised


def test_dino_features_shapes_and_layer_bookkeeping():
    model = small_dinov2()
    batch = torch.stack([features.to_model_input(solid((i * 60, 80, 120))) for i in range(3)])
    out = features.dino_features(model, batch)
    assert out["cls"].shape == out["patch_mean"].shape == out["patch_std"].shape == (3, 4, 384)
    assert out["cls_final"].shape == (3, 384)
    # cls_final must be the final LayerNorm applied to the block-12 CLS token stored in cls[:, 3].
    with torch.no_grad():
        renormed = model.layernorm(torch.from_numpy(out["cls"][:, 3])).numpy()
    np.testing.assert_allclose(renormed, out["cls_final"], atol=1e-4)


def make_shard(path, n_triplets=4):
    with tarfile.open(path, "w") as tar:
        for t in range(n_triplets):
            for k in range(3):
                buffer = io.BytesIO()
                solid((t * 50, k * 80, 100)).save(buffer, format="PNG")
                info = tarfile.TarInfo(f"data/odd_one_out/images/{t:06d}_{k}.png")
                info.size = buffer.tell()
                buffer.seek(0)
                tar.addfile(info, buffer)


def test_extract_script_end_to_end(tmp_path, monkeypatch):
    from sightrhyme import images

    make_shard(tmp_path / "images-000.tar")
    records, _ = images.scan_shard(tmp_path / "images-000.tar")
    index = {"shards": {"images-000.tar": (tmp_path / "images-000.tar").stat().st_size},
             "images": [images.to_dict(r) for r in records]}
    (tmp_path / "index.json").write_text(json.dumps(index))

    spec = importlib.util.spec_from_file_location("extract", REPO_ROOT / "scripts" / "extract_features.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script.features, "load_backbone", lambda device: (small_dinov2().to(device), "test"))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["extract", "--data-dir", str(tmp_path), "--index", str(tmp_path / "index.json"),
                                      "--out-dir", str(out), "--batch-size", "5", "--workers", "2"])
    script.main()

    meta = json.loads((out / "meta.json").read_text())
    names = json.loads((out / "names.json").read_text())
    assert meta["n_images"] == len(names) == 12
    cls = np.load(out / "cls.npy")
    hand = np.load(out / "handcrafted.npy")
    assert cls.shape == (12, 4, 384) and cls.dtype == np.float16 and hand.shape == (12, 519)
    assert np.abs(cls).sum(axis=(1, 2)).min() > 0  # every row was filled
    # Row order must follow names.json: recompute one image directly and compare.
    row = names.index("000002_1.png")
    expected = features.handcrafted(solid((100, 80, 100)))
    np.testing.assert_allclose(hand[row], expected, atol=1e-6)

    with pytest.raises(SystemExit):  # refuses to overwrite a complete run
        script.main()
