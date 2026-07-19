"""Post-process helpers to reduce HDR crunch / oversaturation on VTON results."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def normalize_photoreal(
    image: Image.Image,
    saturation: float = 0.88,
    contrast: float = 0.92,
    highlight_compress: float = 0.35,
) -> Image.Image:
    """
    Soften oversaturated / high-contrast ("HDR") look without smearing detail.

    - saturation < 1 reduces HSV S channel
    - contrast < 1 pulls values toward mid-gray
    - highlight_compress gently rolls off bright spikes
    """
    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    # Mild contrast pull toward midtones
    mid = 127.5
    rgb = mid + (rgb - mid) * contrast

    # Highlight / shadow compress ( Reinhard-ish soft roll)
    if highlight_compress > 0:
        norm = rgb / 255.0
        # compress highlights
        hi = np.clip(norm - 0.65, 0, 1)
        norm = norm - hi * highlight_compress * 0.5
        # lift crushed shadows slightly
        lo = np.clip(0.12 - norm, 0, 1)
        norm = norm + lo * highlight_compress * 0.25
        rgb = np.clip(norm * 255.0, 0, 255)

    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
