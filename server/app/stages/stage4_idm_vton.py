"""
Stage 4: IDM-VTON Processing
=============================
Core try-on generation using upgraded IDM-VTON (DINOv2 + PuLID + preprocessing bundle).
"""

import torch
import numpy as np
from PIL import Image
from typing import Optional

from app.config import settings
from app.models.idm_vton_wrapper import IDMVTONWrapper
from app.models.vton_types import PreprocessingBundle, VTONEngineOutput
from app.utils.job_logger import current_job_logger


class IDMVTONProcessor:
    """IDM-VTON processing with South-Asia preprocessing integration."""

    def __init__(self, pulid_encoder=None):
        self.wrapper = None
        self.pulid_encoder = pulid_encoder
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._init_model()

    def _init_model(self):
        try:
            self.wrapper = IDMVTONWrapper(
                model_path=settings.IDM_VTON_MODEL_PATH,
                device=self.device,
                dtype=torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32,
            )
            print("✅ IDM-VTON processor initialized")
        except Exception as e:
            print(f"⚠️ IDM-VTON init warning: {e}")
            self.wrapper = None

    def set_pulid_encoder(self, pulid_encoder):
        self.pulid_encoder = pulid_encoder

    def process(
        self,
        person_img: Image.Image,
        garment_img: Image.Image,
        preprocessing: PreprocessingBundle,
        category: str = "upper_body",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = 42,
        garment_description: str = "",
        progress_callback=None,
    ) -> VTONEngineOutput:
        if self.wrapper is None:
            self._init_model()

        generator = torch.Generator(device=self.device).manual_seed(seed)

        try:
            return self.wrapper.generate(
                image=np.array(person_img),
                conditioning_image=np.array(garment_img),
                preprocessing=preprocessing,
                height=person_img.size[1],
                width=person_img.size[0],
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                category=category,
                garment_description=garment_description,
                pulid_encoder=self.pulid_encoder,
                progress_callback=progress_callback,
            )
        except Exception as e:
            jlog = current_job_logger()
            msg = f"IDM-VTON generation error: {e}"
            print(f"   {msg}")
            import traceback
            traceback.print_exc()
            if jlog:
                jlog.stage_fail(4, "IDM-VTON", e)
            print("   ❌ IDM-VTON failed — output will be unchanged person (no try-on)")
            return VTONEngineOutput(
                image=person_img.copy(),
                model_parse=preprocessing.semantic_mask,
                debug_images=preprocessing.debug_images,
                preprocessing=preprocessing,
                success=False,
                error=str(e),
            )

    def cleanup(self):
        if self.wrapper is not None:
            self.wrapper.cleanup()
            self.wrapper = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
