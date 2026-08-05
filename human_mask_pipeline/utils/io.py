"""Image I/O helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_image_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    binary = (mask > 0).astype(np.uint8) * 255
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), binary)


def to_uint8_mask(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == np.bool_:
        return mask.astype(np.uint8)
    if mask.max() <= 1:
        return (mask > 0.5).astype(np.uint8)
    return (mask > 0).astype(np.uint8)
