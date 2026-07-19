"""
PuLID Identity Preservation
============================
Pure identity preservation via InsightFace embeddings injected into U-Net
cross-attention with a strict spatial face mask.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.models.unet_garment_injection import PuLIDSpatialAttentionProcessor
from app.utils.face_utils import FaceUtils


class PuLIDIdentityEncoder:
    """
    Extract face identity with InsightFace (ArcFace) for PuLID-style injection.
    Spatial masking ensures face identity does not alter garment colors.
    """

    IDENTITY_DIM = 512

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.app = None
        self.processor = PuLIDSpatialAttentionProcessor(
            identity_dim=self.IDENTITY_DIM,
            cross_dim=2048,
        )
        self._init_insightface()

    def _init_insightface(self):
        if not settings.ENABLE_PULID:
            print("⏭️ PuLID identity injection disabled")
            return

        try:
            from insightface.app import FaceAnalysis

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if torch.cuda.is_available()
                else ["CPUExecutionProvider"]
            )
            self.app = FaceAnalysis(
                name="buffalo_l",
                root=str(settings.MODELS_DIR / "insightface"),
                providers=providers,
            )
            self.app.prepare(ctx_id=settings.CUDA_DEVICE if torch.cuda.is_available() else -1)
            print("✅ InsightFace (PuLID) initialized")
        except Exception as e:
            print(f"⚠️ InsightFace init failed ({e})")
            self.app = None

    @property
    def available(self) -> bool:
        return self.app is not None and settings.ENABLE_PULID

    def extract_face(
        self, image: Image.Image
    ) -> Tuple[Optional[torch.Tensor], Optional[Tuple[int, int, int, int]]]:
        """
        Returns (identity_embedding, face_bbox) or (None, None).
        """
        if not self.available:
            return None, None

        arr = np.array(image.convert("RGB"))
        faces = self.app.get(arr)

        if not faces:
            return None, self._fallback_face_bbox(image)

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox
        embed = torch.tensor(face.normed_embedding, dtype=torch.float32).unsqueeze(0)

        return embed.to(self.device), (x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def _fallback_face_bbox(image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        """Best-effort face box when InsightFace finds no face (PuLID enabled only)."""
        boxes = FaceUtils.detect_face_bboxes(np.array(image.convert("RGB")), min_size=32)
        return boxes[0] if boxes else None

    def apply_to_unet(self, unet, identity_embed: torch.Tensor, face_bbox: tuple, image_size: tuple):
        """Wire PuLID spatial injection into U-Net before denoising."""
        self.processor.set_identity(identity_embed, face_bbox, image_size)
        return self.processor.apply_to_unet(unet, strength=settings.PULID_STRENGTH)

    def cleanup(self):
        self.app = None
