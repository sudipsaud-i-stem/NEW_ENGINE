"""Shared types for IDM-VTON inference."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PIL import Image


@dataclass
class PreprocessingBundle:
    """
    South-Asia-aware preprocessing outputs consumed by IDM-VTON and post-processing.

    Dual-mask strategy: controlnet_mask maps Saree/Dupatta/Pallu to LIP classes so
    IDM-VTON geometry stays compatible; semantic_mask keeps custom class IDs for
    jewelry/pallu preservation in compositing.
    """

    controlnet_mask: Image.Image          # LIP-mapped labels for IDM-VTON masks
    semantic_mask: Image.Image            # Raw custom classes (Jewelry, Dupatta, Pallu…)
    dwpose_skeleton: Image.Image          # DWPose control image (replaces OpenPose)
    densepose: Image.Image
    inpaint_mask: Image.Image
    mask_gray: Image.Image
    hair_alpha: Optional[Image.Image] = None  # Soft ViT-Matting alpha for hair edges
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h for PuLID spatial mask
    keypoints: Optional[dict] = None
    debug_images: Dict[str, Image.Image] = field(default_factory=dict)


@dataclass
class VTONEngineOutput:
    """Full inference result with preprocessing debug images."""

    image: Image.Image
    model_parse: Image.Image                # semantic_mask for compositing
    debug_images: Dict[str, Image.Image] = field(default_factory=dict)
    preprocessing: Optional[PreprocessingBundle] = None
    success: bool = True
    error: Optional[str] = None
