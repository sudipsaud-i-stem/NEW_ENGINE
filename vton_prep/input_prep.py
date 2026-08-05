"""Stage 1: Person image prep — upscale, denoise, CLAHE, sharpen (person-aware)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .config import VtonPrepConfig


def prepare_person_image(
    image_bgr: np.ndarray,
    config: VtonPrepConfig,
    person_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a cleaner person image for downstream parsing / masking."""
    out = image_bgr.copy()
    mask = None
    if person_mask is not None:
        mask = (person_mask > 0).astype(np.uint8)
        if mask.shape[:2] != out.shape[:2]:
            mask = cv2.resize(
                mask, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST
            )

    if config.enable_upscale:
        h, w = out.shape[:2]
        long_side = max(h, w)
        if long_side < config.min_long_side:
            scale = config.min_long_side / float(long_side)
            out = cv2.resize(
                out,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
            if mask is not None:
                mask = cv2.resize(
                    mask,
                    (out.shape[1], out.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

    if config.enable_denoise:
        out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 7, 21)

    if config.enable_clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=config.clahe_clip, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        if mask is not None:
            l = np.where(mask > 0, l_clahe, l)
        else:
            l = l_clahe
        out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        # Mild exposure lift if person region is dark
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        mean_l = float(gray[mask > 0].mean()) if mask is not None and mask.any() else float(gray.mean())
        if mean_l < 90:
            gamma = 0.85
            table = np.array(
                [((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8
            )
            lifted = cv2.LUT(out, table)
            if mask is not None:
                out = np.where(mask[:, :, None] > 0, lifted, out)
            else:
                out = lifted

    if config.enable_sharpen:
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        sharpened = cv2.addWeighted(
            out, 1.0 + config.sharpen_amount, blur, -config.sharpen_amount, 0
        )
        if mask is not None:
            out = np.where(mask[:, :, None] > 0, sharpened, out)
        else:
            out = sharpened

    # Keep white background outside person for cleaner parser input
    if mask is not None:
        out = out.copy()
        out[mask == 0] = 255

    return out
