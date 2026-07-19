"""Post-paste-back original hands after VTON generation.

Generation uses a tight atomic hand hull (no safety pad). After IDM + composite,
we surgically restore original hand pixels with a 2–3px feather so fingers stay
identical to the source photo.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def remap_mask_to_size(
    mask: Image.Image | np.ndarray,
    target_size: tuple[int, int],
    original_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Map a NE-canvas mask onto target (W, H), via original resolution if given."""
    if isinstance(mask, Image.Image):
        arr = np.array(mask.convert("L"))
    else:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
    arr = ((arr > 127) * 255).astype(np.uint8)
    if original_size is not None:
        ow, oh = int(original_size[0]), int(original_size[1])
        if ow > 0 and oh > 0 and (arr.shape[1], arr.shape[0]) != (ow, oh):
            arr = cv2.resize(arr, (ow, oh), interpolation=cv2.INTER_NEAREST)
    tw, th = int(target_size[0]), int(target_size[1])
    if (arr.shape[1], arr.shape[0]) != (tw, th):
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_NEAREST)
    return arr


def post_paste_back_hands(
    generated_img: Image.Image,
    original_img: Image.Image,
    tight_hand_mask: Image.Image | np.ndarray,
    *,
    original_size: tuple[int, int] | None = None,
    paste_dilate_px: int = 5,
    feather_ksize: int = 9,
) -> Image.Image:
    """
    Paste original hands over the generated image with a soft alpha edge.

    ``paste_dilate_px`` is the post-generation safety margin (not used during IDM).
    """
    gen = generated_img.convert("RGB")
    orig = original_img.convert("RGB")
    if orig.size != gen.size:
        orig = orig.resize(gen.size, Image.LANCZOS)

    hand = remap_mask_to_size(tight_hand_mask, gen.size, original_size=original_size)
    if paste_dilate_px and paste_dilate_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (paste_dilate_px | 1, paste_dilate_px | 1)
        )
        hand = cv2.dilate(hand, k, iterations=1)

    if np.count_nonzero(hand) < 20:
        return gen

    gen_arr = np.array(gen, dtype=np.float32)
    orig_arr = np.array(orig, dtype=np.float32)

    # Exact paste on the generation silhouette; skin-gate only the dilate ring
    # so shirt webbing around fingers isn't dragged onto the new garment.
    base = remap_mask_to_size(tight_hand_mask, gen.size, original_size=original_size)
    ring = cv2.bitwise_and(hand, cv2.bitwise_not(base))
    ycrcb = cv2.cvtColor(orig_arr.astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[..., 1].astype(np.float32), ycrcb[..., 2].astype(np.float32)
    skin = ((cr > 125) & (cr < 185) & (cb > 70) & (cb < 140)).astype(np.uint8) * 255
    ring_skin = cv2.bitwise_and(ring, skin)

    # Hard-paste the atomic silhouette (bit-exact fingers), feather only the rim.
    alpha = np.zeros(base.shape, dtype=np.float32)
    alpha[base > 127] = 1.0
    if np.count_nonzero(ring_skin) > 0:
        ksize = feather_ksize if feather_ksize % 2 == 1 else feather_ksize + 1
        rim = cv2.GaussianBlur(ring_skin, (ksize, ksize), 0).astype(np.float32) / 255.0
        alpha = np.maximum(alpha, rim)
    alpha = alpha[..., None]

    final = (orig_arr * alpha + gen_arr * (1.0 - alpha)).astype(np.uint8)
    return Image.fromarray(final)
