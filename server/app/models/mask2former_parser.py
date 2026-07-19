"""
Mask2Former Dual-Mask Parser
=============================
Custom human parsing for South Asian garments (Saree, Lehenga, Dupatta, Pallu, Jewelry).

Dual-mask strategy:
  - semantic_mask: raw custom class IDs for post-processing preservation
  - controlnet_mask: maps custom classes → standard LIP IDs so IDM-VTON ControlNet
    and get_mask_location() receive geometry they understand
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.utils.model_paths import resolve_model_file

# Standard LIP dataset labels (bundled IDM-VTON parser)
LIP_LABEL = {
    "background": 0,
    "hat": 1,
    "hair": 2,
    "sunglasses": 3,
    "upper_clothes": 4,
    "skirt": 5,
    "pants": 6,
    "dress": 7,
    "belt": 8,
    "left_shoe": 9,
    "right_shoe": 10,
    "head": 11,
    "left_leg": 12,
    "right_leg": 13,
    "left_arm": 14,
    "right_arm": 15,
    "bag": 16,
    "scarf": 17,
    "neck": 18,
}

# Custom South-Asian garment classes (IDs >= 30 to avoid LIP collision)
CUSTOM_LABEL = {
    "saree": 30,
    "dupatta": 31,
    "pallu": 32,
    "jewelry": 33,
    "lehenga": 34,
    "blouse": 35,
}

# Map custom garment geometry → LIP classes for IDM-VTON compatibility
CUSTOM_TO_LIP: Dict[int, int] = {
    CUSTOM_LABEL["saree"]: LIP_LABEL["dress"],
    CUSTOM_LABEL["dupatta"]: LIP_LABEL["scarf"],
    CUSTOM_LABEL["pallu"]: LIP_LABEL["upper_clothes"],
    CUSTOM_LABEL["lehenga"]: LIP_LABEL["dress"],
    CUSTOM_LABEL["blouse"]: LIP_LABEL["upper_clothes"],
    CUSTOM_LABEL["jewelry"]: LIP_LABEL["neck"],  # geometry hint only; preserved via semantic_mask
}


@dataclass
class DualMaskResult:
    semantic_mask: Image.Image
    controlnet_mask: Image.Image
    color_viz: Image.Image


class Mask2FormerParser:
    """
    Wrapper for custom Mask2Former weights (user-provided).
    Falls back to bundled LIP parser when weights are absent.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.fallback_parser = None
        self._load()

    def _resolve_weights(self) -> Optional[Path]:
        path = resolve_model_file(
            settings.MASK2FORMER_MODEL_PATH,
            settings.MODELS_DIR / "mask2former",
            "model_final.pth",
        )
        return path if path.exists() else None

    def _load(self):
        weights = self._resolve_weights()
        if weights is None:
            print("[VTON] Mask2Former weights missing — using LIP parser")
            self._init_fallback()
            return

        try:
            checkpoint = torch.load(weights, map_location=self.device)
            if isinstance(checkpoint, dict) and "model" in checkpoint:
                self._checkpoint = checkpoint
                print(f"[VTON] Mask2Former weights loaded: {weights}")
            else:
                print("[VTON] Mask2Former checkpoint unrecognized — using LIP parser")
                self._init_fallback()
        except Exception as e:
            print(f"[VTON] Mask2Former load failed ({e}) — using LIP parser")
            self._init_fallback()

    def _init_fallback(self):
        try:
            import sys
            vendor = settings.PROJECT_DIR / "app" / "third_party" / "idm_vton"
            humanparsing = vendor / "preprocess" / "humanparsing"
            for p in (str(vendor), str(humanparsing)):
                if p not in sys.path:
                    sys.path.insert(0, p)

            # Resolve SCHP weights path
            schp_path = settings.SCHP_MODEL_PATH or ""
            if schp_path:
                schp_weights = settings.PROJECT_DIR / schp_path if not schp_path.startswith("/") else Path(schp_path)
            else:
                schp_weights = settings.PROJECT_DIR / "models" / "schp" / "exp-schp-201908261155-lip.pth"

            if schp_weights.exists():
                from schp_parser import SCHPParser
                gpu_id = settings.CUDA_DEVICE if torch.cuda.is_available() else 0
                self.fallback_parser = SCHPParser(
                    gpu_id=gpu_id,
                    weights=str(schp_weights),
                )
                print("[VTON] SCHP human parser ready (ResNet-101, 20-class LIP)")
            else:
                raise FileNotFoundError(f"SCHP weights not found at {schp_weights}")
        except Exception as e:
            print(f"[VTON] SCHP unavailable ({e}) — falling back to LIP ONNX parser")
            try:
                from preprocess.humanparsing.run_parsing import Parsing
                gpu_id = settings.CUDA_DEVICE if torch.cuda.is_available() else 0
                self.fallback_parser = Parsing(gpu_id)
                print("[VTON] LIP ONNX human parser ready")
            except Exception as e2:
                print(f"[VTON] LIP parser also unavailable: {e2}")

    def parse(self, image: Image.Image, size: Tuple[int, int] = (384, 512)) -> DualMaskResult:
        """Return dual masks at full resolution."""
        w, h = image.size
        small = image.convert("RGB").resize(size, Image.LANCZOS)

        if self.model is not None:
            semantic = self._infer_mask2former(small)
        elif self.fallback_parser is not None:
            semantic_pil, _ = self.fallback_parser(small)
            semantic = np.array(semantic_pil, dtype=np.uint8)
        else:
            semantic = np.zeros((size[1], size[0]), dtype=np.uint8)

        controlnet = self._to_controlnet_mask(semantic)
        semantic_full = Image.fromarray(semantic).resize((w, h), Image.NEAREST)
        controlnet_full = Image.fromarray(controlnet).resize((w, h), Image.NEAREST)
        color_viz = self._colorize(semantic_full)

        return DualMaskResult(
            semantic_mask=semantic_full,
            controlnet_mask=controlnet_full,
            color_viz=color_viz,
        )

    def _infer_mask2former(self, image: Image.Image) -> np.ndarray:
        """Run Mask2Former inference when full model graph is wired by user."""
        # Hook point for user-provided Mask2Former forward pass
        raise NotImplementedError("Wire Mask2Former forward in _infer_mask2former")

    @staticmethod
    def _to_controlnet_mask(semantic: np.ndarray) -> np.ndarray:
        """Map custom South-Asian classes back to LIP IDs for IDM-VTON geometry."""
        control = semantic.copy()
        for custom_id, lip_id in CUSTOM_TO_LIP.items():
            control[semantic == custom_id] = lip_id
        return control

    @staticmethod
    def _colorize(parse: Image.Image) -> Image.Image:
        palette = {
            0: (0, 0, 0),
            4: (128, 0, 128),
            7: (255, 0, 255),
            11: (255, 200, 150),
            14: (0, 128, 255),
            15: (0, 200, 255),
            30: (200, 50, 50),
            31: (50, 200, 50),
            32: (200, 200, 50),
            33: (255, 215, 0),
            34: (180, 80, 180),
        }
        arr = np.array(parse)
        h, w = arr.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for label, color in palette.items():
            rgb[arr == label] = color
        return Image.fromarray(rgb)

    def cleanup(self):
        self.model = None
        self.fallback_parser = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
