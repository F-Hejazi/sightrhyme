"""Tests for sightrhyme.images and scripts/index_images.py on small synthetic tar shards."""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sightrhyme import images  # noqa: E402

PREFIX = "data/odd_one_out/images/"


def png_bytes(width, height, color=(200, 100, 50)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def shards(tmp_path):
    """Two shards: triplet 000001 complete, 000002 missing one image, 000003 absent,
    plus an extra image, a duplicate, a broken PNG, a macOS '._' file, a folder and a text file."""
    with tarfile.open(tmp_path / "images-000.tar", "w") as tar:
        folder = tarfile.TarInfo("data/odd_one_out/images")
        folder.type = tarfile.DIRTYPE
        tar.addfile(folder)
        for k in range(3):
            add(tar, f"{PREFIX}000001_{k}.png", png_bytes(64, 48, (k * 80, 0, 0)))
        add(tar, f"{PREFIX}000002_0.png", png_bytes(32, 32))
        add(tar, f"{PREFIX}._000002_0.png", b"mac metadata")
        add(tar, "README.txt", b"hello")
    with tarfile.open(tmp_path / "images-001.tar", "w") as tar:
        add(tar, f"{PREFIX}000002_1.png", b"not a png at all")
        add(tar, f"{PREFIX}999999_0.png", png_bytes(16, 16))           # not in any split
        add(tar, f"{PREFIX}000001_0.png", png_bytes(64, 48, (0, 0, 0)))  # duplicate, same size
    splits = {"splits": {"train": ["000001", "000002"], "val": [], "test": ["000003"]}}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    return tmp_path


def test_scan_read_and_decode(shards):
    records, other = images.scan_shard(shards / "images-000.tar")
    names = sorted(r.name for r in records)
    assert names == ["000001_0.png", "000001_1.png", "000001_2.png", "000002_0.png"]
    assert sorted(other) == ["README.txt", f"{PREFIX}._000002_0.png"]

    rec = next(r for r in records if r.name == "000001_1.png")
    data = images.read_bytes(shards, rec)
    assert images.png_dimensions(data) == (64, 48)
    img = images.open_image(shards, rec)
    assert img.mode == "RGB" and img.size == (64, 48) and img.getpixel((0, 0)) == (80, 0, 0)
    assert images.from_dict(images.to_dict(rec)) == rec


def test_png_dimensions_rejects_garbage():
    with pytest.raises(ValueError):
        images.png_dimensions(b"not a png at all" + b"\0" * 16)


def test_index_script_end_to_end(shards):
    index_path = shards / "index.json"
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "index_images.py"), "--data-dir", str(shards),
         "--index", str(index_path), "--report-dir", str(shards / "report"), "--splits", str(shards / "splits.json")],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((shards / "report" / "image_audit.json").read_text())
    assert report["coverage"]["train"] == {"triplets": 2, "complete": 1, "partial": 1, "no_images": 0}
    assert report["coverage"]["test"] == {"triplets": 1, "complete": 0, "partial": 0, "no_images": 1}
    assert report["missing_images"] == ["000002_2.png", "000003_0.png", "000003_1.png", "000003_2.png"]
    assert report["extra_images_not_in_splits"] == 1
    assert report["invalid_png_headers"] == ["000002_1.png"]
    assert [d["name"] for d in report["duplicates"]] == ["000001_0.png"]
    assert report["dimensions"] == {"64x48": 3, "32x32": 1}

    index = json.loads(index_path.read_text())
    first = next(r for r in index["images"] if r["name"] == "000001_0.png")
    assert first["shard"] == "images-000.tar"  # the first occurrence wins
