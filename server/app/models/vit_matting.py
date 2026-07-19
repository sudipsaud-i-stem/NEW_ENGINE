"""
ViT-Matting Hair Alpha
=======================
Soft alpha mattes for dark hair — hard binary masks erase flyaways common in
South Asian portraits with heavy jewelry and ornate hairstyles.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.config import settings
from app.utils.model_paths import resolve_model_file


class ViTHairMatting:
    """Generate soft hair alpha using ViT-Matting (user-provided weights)."""

    HAIR_LABEL = 2  # LIP hair class id

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._load()

    def _load(self):
        weights = resolve_model_file(
            settings.VIT_MATTING_MODEL_PATH,
            settings.MODELS_DIR / "vit-matting",
            "vit_matting.pth",
        )
        if not weights.exists():
            print("⚠️ ViT-Matting weights not found — using soft edge fallback")
            return

        try:
            checkpoint = torch.load(weights, map_location=self.device)
            # User wires full ViT-Matting architecture; store checkpoint for lazy init
            self._checkpoint = checkpoint
            print(f"✅ ViT-Matting checkpoint loaded: {weights}")
        except Exception as e:
            print(f"⚠️ ViT-Matting load failed: {e}")

    def extract_hair_alpha(
        self,
        image: Image.Image,
        semantic_mask: Optional[Image.Image] = None,
    ) -> Image.Image:
        """
        Return grayscale alpha matte (255 = hair, 0 = background) with soft edges.
        """
        if self.model is not None:
            return self._infer_vit(image)

        # Fallback: soften binary hair region from semantic mask
        if semantic_mask is not None:
            arr = np.array(semantic_mask.resize(image.size, Image.NEAREST))
            hair_binary = (arr == self.HAIR_LABEL).astype(np.float32)
            if hair_binary.max() > 0:
                import cv2
                soft = cv2.GaussianBlur(hair_binary, (0, 0), sigmaX=3.0)
                return Image.fromarray((soft * 255).astype(np.uint8), mode="L")

        return Image.new("L", image.size, 0)

    def _infer_vit(self, image: Image.Image) -> Image.Image:
        """Hook for full ViT-Matting forward pass."""
        raise NotImplementedError("Wire ViT-Matting forward in _infer_vit")

    def cleanup(self):
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
