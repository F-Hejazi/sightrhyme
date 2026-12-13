"""Random access to TPIPS images stored inside tar shards, without unpacking them.

A tar file is a simple concatenation: header, file bytes, header, file bytes...
We scan each shard once, record where every image's bytes start (`offset`) and
how long they are (`size`), and save that index. Afterwards any image can be
read with one seek + one read, in any order. Unpacking 73k files instead would
cost ~26 GB of extra disk and a slow extraction step.
"""

from __future__ import annotations

import io
import re
import struct
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path

# TPIPS image files are named <triplet id>_<position>.png. Matching on the base
# name ignores whatever folder prefix the shard uses, and rejects macOS "._*"
# metadata files that sometimes end up in archives.
IMAGE_NAME = re.compile(r"\d+_[012]\.png")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class ImageRecord:
    name: str    # base name, e.g. "006071_0.png" (matches the end of p*_path in the labels)
    shard: str   # tar file name, e.g. "images-003.tar"
    offset: int  # byte position of the image data inside the shard
    size: int    # number of bytes


def scan_shard(shard_path: Path) -> tuple[list[ImageRecord], list[str]]:
    """Index one shard. Returns (image records, names of members that are not TPIPS images)."""
    records, other = [], []
    with tarfile.open(shard_path, mode="r:") as tar:  # "r:" = uncompressed tar, required for seeking
        for member in tar:
            if not member.isfile():
                continue  # directories, links
            base = member.name.rsplit("/", 1)[-1]
            if IMAGE_NAME.fullmatch(base):
                records.append(ImageRecord(base, shard_path.name, member.offset_data, member.size))
            else:
                other.append(member.name)
    return records, other


def read_bytes(data_dir: Path, record: ImageRecord) -> bytes:
    """Read one image's raw bytes straight from its shard."""
    with open(Path(data_dir) / record.shard, "rb") as handle:
        handle.seek(record.offset)
        data = handle.read(record.size)
    if len(data) != record.size:
        raise IOError(f"{record.name}: expected {record.size} bytes, got {len(data)} (truncated shard?)")
    return data


def png_dimensions(data: bytes) -> tuple[int, int]:
    """(width, height) from the PNG header, without decoding the pixels."""
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("not a valid PNG header")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def open_image(data_dir: Path, record: ImageRecord):
    """Decode an image as an RGB PIL image."""
    from PIL import Image  # imported here so indexing works without Pillow

    with Image.open(io.BytesIO(read_bytes(data_dir, record))) as img:
        return img.convert("RGB")


def to_dict(record: ImageRecord) -> dict:
    return asdict(record)


def from_dict(row: dict) -> ImageRecord:
    return ImageRecord(**row)
