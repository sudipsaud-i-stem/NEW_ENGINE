"""
Stage 5b: Skin Tone Correction
================================
Corrects ashy/orange skin shifts common in diffusion VTON on brown skin tones.

Compares original vs generated skin in LAB space and applies a mild shift so
South Asian / Nepali skin tones match the input portrait.
"""

import cv2
import numpy as np
from PIL import Image

from app.models.mask2former_parser import LIP_LABEL
from app.utils.face_utils import FaceUtils


class SkinToneCorrector:
    """LAB-space skin tone matching for South Asian portraits."""

    SKIN_LABELS = {
        LIP_LABEL["head"],
        LIP_LABEL["neck"],
        LIP_LABEL["left_arm"],
        LIP_LABEL["right_arm"],
    }

    def correct(
        self,
        original: Image.Image,
        generated: Image.Image,
        semantic_mask: Image.Image,
        strength: float = 0.65,
    ) -> Image.Image:
        """
        Apply mild LAB color transfer on skin regions only.

        strength: 0 = no change, 1 = full mean-color match
        """
        if original.size != generated.size:
            original = original.resize(generated.size, Image.LANCZOS)

        w, h = generated.size
        parse = np.array(semantic_mask.resize((w, h), Image.NEAREST))

        skin_mask = np.zeros(parse.shape, dtype=bool)
        for lid in self.SKIN_LABELS:
            skin_mask |= parse == lid

        # Include face region even if parsing missed neck
        skin_mask = self._expand_face_skin(original, skin_mask)

        if skin_mask.sum() < 100:
            return generated

        orig_lab = cv2.cvtColor(np.array(original), cv2.COLOR_RGB2LAB).astype(np.float32)
        gen_lab = cv2.cvtColor(np.array(generated), cv2.COLOR_RGB2LAB).astype(np.float32)

        orig_mean = orig_lab[skin_mask].mean(axis=0)
        gen_mean = gen_lab[skin_mask].mean(axis=0)
        delta = (orig_mean - gen_mean) * strength

        corrected = gen_lab.copy()
        corrected[skin_mask] = np.clip(corrected[skin_mask] + delta, 0, 255)

        result_rgb = cv2.cvtColor(corrected.astype(np.uint8), cv2.COLOR_LAB2RGB)
        # Only apply correction inside skin mask — leave garment untouched
        orig_rgb = np.array(generated)
        mask_f = skin_mask[..., np.newaxis].astype(np.float32)
        blended = (result_rgb * mask_f + orig_rgb * (1 - mask_f)).astype(np.uint8)

        return Image.fromarray(blended)

    @staticmethod
    def _expand_face_skin(original: Image.Image, skin_mask: np.ndarray) -> np.ndarray:
        """Add detected face region to skin mask."""
        mask = skin_mask.copy()
        for x, y, w, h in FaceUtils.detect_face_bboxes(np.array(original), min_size=32):
            mask[y:y + h, x:x + w] = True
        return mask
