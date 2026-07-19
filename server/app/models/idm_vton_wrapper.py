"""
IDM-VTON Model Wrapper
=======================
Production wrapper delegating to the upgraded IDM-VTON inference engine.
"""

import torch
import numpy as np
from PIL import Image
from typing import Optional

from app.config import settings
from app.models.idm_vton_engine import IDMVTONEngine
from app.models.vton_types import PreprocessingBundle, VTONEngineOutput


class IDMVTONWrapper:
    """Wrapper for IDM-VTON virtual try-on generation."""

    def __init__(
        self,
        model_path: str = "",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.model_path = model_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (
            torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32
        )
        self.engine = IDMVTONEngine()
        self.loaded = False

    def load(self):
        if self.loaded or self.engine.loaded:
            self.loaded = self.engine.loaded
            return
        self.engine.load()
        self.loaded = self.engine.loaded

    def generate(
        self,
        image: np.ndarray,
        conditioning_image: np.ndarray,
        preprocessing: PreprocessingBundle,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 2.0,
        generator: Optional[torch.Generator] = None,
        category: str = "upper_body",
        garment_description: str = "",
        pulid_encoder=None,
        progress_callback=None,
        **kwargs,
    ) -> VTONEngineOutput:
        """Generate virtual try-on with precomputed preprocessing bundle."""
        self.load()

        person_pil = Image.fromarray(image).convert("RGB")
        garment_pil = Image.fromarray(conditioning_image).convert("RGB")

        seed = 42
        if generator is not None:
            seed = generator.initial_seed()

        out_h = height or 1024
        out_w = width or 768

        return self.engine.generate(
            person_image=person_pil,
            garment_image=garment_pil,
            preprocessing=preprocessing,
            category=category,
            num_inference_steps=num_inference_steps,
            guidance_scale=min(guidance_scale, 3.0) if guidance_scale > 3.0 else guidance_scale,
            seed=seed,
            width=out_w,
            height=out_h,
            garment_description=garment_description,
            pulid_encoder=pulid_encoder,
            progress_callback=progress_callback,
        )

    def cleanup(self):
        self.engine.cleanup()
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
