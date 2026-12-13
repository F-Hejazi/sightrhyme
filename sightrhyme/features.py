"""Frozen DINOv2 features and handcrafted color descriptors, computed once per image.

Every experiment reads these cached arrays instead of re-running the backbone,
so trained heads take seconds and the GPU is only needed for extraction.

What is stored per image (all from one forward pass):
  cls          (4, 384)  CLS token after blocks 3, 6, 9, 12 (before the final LayerNorm)
  patch_mean   (4, 384)  mean of the 256 patch tokens at those blocks
  patch_std    (4, 384)  standard deviation of the patch tokens at those blocks
  cls_final    (384,)    CLS after the final LayerNorm: the standard DINOv2 image embedding
  handcrafted  (519,)    color statistics, see HANDCRAFTED_NAMES
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import torch
from PIL import Image

MODEL_NAME = "facebook/dinov2-small"  # ViT-S/14, 22M parameters, no registers
LAYERS = (3, 6, 9, 12)
IMAGE_SIZE = 224  # 16 x 16 patches of 14 px
# ImageNet statistics, the normalization DINOv2 was trained with.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HIST_BINS = 8  # per Lab channel -> 512-bin joint histogram
HANDCRAFTED_NAMES = (
    ["lab_L_mean", "lab_a_mean", "lab_b_mean", "hsv_S_mean", "hsv_V_mean",
     "lum_right_minus_left", "lum_bottom_minus_top"]
    + [f"lab_hist_{i}" for i in range(HIST_BINS ** 3)]
)


def load_backbone(device: str):
    """DINOv2 ViT-S/14 in eval mode, gradients off. Returns (model, revision hash)."""
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(MODEL_NAME).to(device).eval()
    model.requires_grad_(False)
    revision = getattr(model.config, "_commit_hash", None)
    return model, revision


def to_model_input(img: Image.Image) -> torch.Tensor:
    """Resize the whole image to 224 x 224 and normalize. No cropping.

    We deliberately avoid the Hugging Face default preprocessing, which resizes
    to 256 and center-crops 224: cropping removes the frame edges, which carry
    camera-distance and framing information. TPIPS images are all 512 x 512
    (checked in T3), so a direct resize keeps the full frame without distortion.
    """
    if img.size[0] != img.size[1]:
        raise ValueError(f"expected a square image, got {img.size}")
    resized = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)  # Pillow's bicubic is antialiased
    array = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def handcrafted(img: Image.Image) -> np.ndarray:
    """Cheap color descriptors (E0 baselines), computed on a 128 px copy for speed.

    lab_b_mean: yellow-blue axis, a proxy for warmth. hsv_S_mean: saturation.
    lum_*: brightness difference between image halves, a crude light-direction cue.
    lab_hist: joint 8x8x8 Lab color histogram, a generic low-level descriptor.
    """
    rgb = np.asarray(img.resize((128, 128), Image.BILINEAR), dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)  # 8-bit OpenCV Lab: L in 0..255, a/b offset by 128
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lum = lab[..., 0].astype(np.float32)
    half = lum.shape[1] // 2
    stats = [
        lab[..., 0].mean(), lab[..., 1].mean() - 128, lab[..., 2].mean() - 128,
        hsv[..., 1].mean(), hsv[..., 2].mean(),
        lum[:, half:].mean() - lum[:, :half].mean(),
        lum[half:, :].mean() - lum[:half, :].mean(),
    ]
    hist = cv2.calcHist([lab], [0, 1, 2], None, [HIST_BINS] * 3, [0, 256] * 3).ravel()
    hist = hist / hist.sum()
    return np.concatenate([np.array(stats, dtype=np.float32), hist.astype(np.float32)])


@torch.no_grad()
def dino_features(model, batch: torch.Tensor) -> dict[str, np.ndarray]:
    """Run the frozen backbone on a batch (B, 3, 224, 224) and pool its tokens."""
    out = model(pixel_values=batch, output_hidden_states=True)
    # hidden_states[0] is the patch embedding; hidden_states[i] is the output of block i.
    stacked = torch.stack([out.hidden_states[i] for i in LAYERS], dim=1)  # (B, 4, 1 + 256, 384)
    expected_tokens = 1 + (IMAGE_SIZE // 14) ** 2
    if stacked.shape[2] != expected_tokens:
        raise RuntimeError(f"expected {expected_tokens} tokens, got {stacked.shape[2]}")
    cls, patches = stacked[:, :, 0], stacked[:, :, 1:]
    return {
        "cls": cls.float().cpu().numpy(),
        "patch_mean": patches.mean(dim=2).float().cpu().numpy(),
        "patch_std": patches.std(dim=2).float().cpu().numpy(),
        "cls_final": out.pooler_output.float().cpu().numpy(),  # final LayerNorm applied to CLS
    }


class TarImageDataset(torch.utils.data.Dataset):
    """Reads images straight out of the tar shards using the T3 index.

    Each DataLoader worker keeps its own open file handles: handles cannot be
    shared across processes, and reopening a 2 GB file per image is wasteful.
    """

    def __init__(self, data_dir, records):
        self.data_dir = data_dir
        self.records = records
        self._handles = {}

    def __len__(self):
        return len(self.records)

    def _read(self, record) -> bytes:
        handle = self._handles.get(record.shard)
        if handle is None:
            handle = self._handles[record.shard] = open(self.data_dir / record.shard, "rb")
        handle.seek(record.offset)
        data = handle.read(record.size)
        if len(data) != record.size:
            raise IOError(f"{record.name}: truncated read")
        return data

    def __getitem__(self, i):
        with Image.open(io.BytesIO(self._read(self.records[i]))) as img:
            rgb = img.convert("RGB")
        return i, to_model_input(rgb), torch.from_numpy(handcrafted(rgb))
