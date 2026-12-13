"""Tests for scripts/build_gallery.py with fake Open Images metadata and a fake downloader."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

transformers = pytest.importorskip("transformers")


def load_script():
    spec = importlib.util.spec_from_file_location("build_gallery", REPO_ROOT / "scripts" / "build_gallery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jpeg(width, height, color):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def write_meta(meta_dir):
    meta_dir.mkdir(parents=True)
    (meta_dir / "classes.csv").write_text("LabelName,DisplayName\n/m/01,Cat\n/m/02,Staircase\n/m/03,Shell\n")
    (meta_dir / "labels.csv").write_text(
        "ImageID,Source,LabelName,Confidence\n"
        "a1,verification,/m/01,1\na1,verification,/m/02,0\n"   # a1: Cat (Staircase rejected)
        "b2,verification,/m/02,1\nb2,verification,/m/03,1\n"   # b2: Shell, Staircase
        "c3,verification,/m/03,1\n"                            # c3: rotated -> excluded
        "d4,verification,/m/01,0\n"                            # d4: no positive label -> excluded
        "e5,verification,/m/03,1\n")                           # e5: download fails
    header = "ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n"
    rows = [f"{i},validation,http://x/{i}.jpg,http://x/{i},https://creativecommons.org/licenses/by/2.0/,,author {i},title {i},1,m,,{rot}"
            for i, rot in (("a1", "0.0"), ("b2", "0.0"), ("c3", "90.0"), ("d4", "0.0"), ("e5", "0.0"))]
    (meta_dir / "images.csv").write_text(header + "\n".join(rows) + "\n")


def test_candidates_filter_rotation_and_negative_labels(tmp_path):
    script = load_script()
    write_meta(tmp_path / "meta")
    labels, info = script.candidate_images(tmp_path / "meta")
    assert labels == {"a1": ["Cat"], "b2": ["Shell", "Staircase"], "e5": ["Shell"]}
    assert info["b2"]["Author"] == "author b2"


def test_square_crop_keeps_the_center():
    script = load_script()
    img = Image.new("RGB", (300, 100), (0, 0, 255))
    img.paste((255, 0, 0), (100, 0, 200, 100))  # red center third
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    out = script.square_crop(buffer.getvalue(), 64)
    assert out.size == (64, 64) and out.getpixel((32, 32)) == (255, 0, 0) and out.getpixel((1, 32))[0] > 200


def test_build_gallery_end_to_end(tmp_path, monkeypatch):
    from test_features import small_dinov2

    script = load_script()
    out = tmp_path / "gallery"
    write_meta(out / "meta")
    served = {"a1": jpeg(640, 480, (200, 120, 40)), "b2": jpeg(480, 640, (40, 120, 200))}

    def fake_fetch(url, timeout=30.0):
        image_id = url.rsplit("/", 1)[-1].removesuffix(".jpg")
        if image_id not in served:
            raise OSError("404")
        return served[image_id]

    monkeypatch.setattr(script, "fetch_bytes", fake_fetch)
    monkeypatch.setattr(script, "save_standardization", lambda *a: None)
    from sightrhyme import features
    monkeypatch.setattr(features, "load_backbone", lambda device: (small_dinov2().to(device), "test"))
    monkeypatch.setattr(sys, "argv", ["build", "--out-dir", str(out), "--meta-dir", str(out / "meta"),
                                      "--n", "3", "--size", "64", "--threads", "2"])
    script.main()

    gallery = json.loads((out / "gallery.json").read_text())
    assert sorted(g["id"] for g in gallery["images"]) == ["a1", "b2"]
    assert gallery["n_downloaded"] == 2  # e5 failed and was skipped, not fatal
    names = json.loads((out / "features" / "names.json").read_text())
    cls = np.load(out / "features" / "cls.npy")
    assert cls.shape == (2, 4, 384) and set(names) == {"a1", "b2"}
    assert Image.open(out / "images" / "a1.jpg").size == (64, 64)
    assert (out / "features" / "meta.json").exists()
