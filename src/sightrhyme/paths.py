"""Every file location the project uses, defined once.

Defaults match Google Colab. Override with environment variables to run elsewhere:
    SIGHTRHYME_DATA   folder holding the TPIPS download (tar shards + *_split.jsonl)
    SIGHTRHYME_DRIVE  persistent folder for features and results (Google Drive on Colab)
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

# Raw TPIPS data: large, temporary (Colab local disk), never committed.
DATA_DIR = Path(os.environ.get("SIGHTRHYME_DATA", "/content/tpips"))
SPLIT_FILES = {split: DATA_DIR / f"{split}_split.jsonl" for split in ("train", "val", "test")}

# Persistent outputs: survive a Colab disconnect.
DRIVE_DIR = Path(os.environ.get("SIGHTRHYME_DRIVE", "/content/drive/MyDrive/sightrhyme"))
FEATURES_DIR = DRIVE_DIR / "features"
RESULTS_DIR = DRIVE_DIR / "results"
IMAGE_INDEX = DRIVE_DIR / "image_index.json"  # where each image sits inside the tar shards (built by scripts/index_images.py)
