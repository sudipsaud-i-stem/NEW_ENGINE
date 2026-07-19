"""
SUPIR Super-Resolution Engine
==============================
Final 4K photorealistic upscaling with garment texture lock via ControlNet Tile.

Inpaints only the garment region at low denoising strength (0.35) using the
original flat-lay garment as ControlNet Tile condition — preserves Zari/embroidery
before full-image SUPIR upscale.
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.utils.model_paths import resolve_model_file


class SUPIRUpscaler:
    """
    SUPIR 4K upscaling with ControlNet Tile garment refinement.

    Does NOT use SD 1.5 — uses SUPIR native checkpoint or SDXL photorealistic fallback.
    """

    GARMENT_DENOISE = 0.35  # Low strength locks embroidery/prints without hallucination
    TARGET_SCALE = 4

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32
        self.supir_pipeline = None
        self.tile_controlnet = None
        self.tile_pipeline = None

    def _load(self):
        supir_ckpt = resolve_model_file(
            settings.SUPIR_MODEL_PATH,
            settings.MODELS_DIR / "supir",
            "SUPIR-v0Q.ckpt",
        )

        if supir_ckpt.exists():
            try:
                # Hook for full SUPIR pipeline when weights are present
                print(f"✅ SUPIR checkpoint found: {supir_ckpt}")
                self._supir_ckpt = supir_ckpt
            except Exception as e:
                print(f"⚠️ SUPIR load failed: {e}")

        # ControlNet Tile for garment texture lock (SDXL photorealistic, not SD1.5)
        try:
            from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

            cn_path = settings.CONTROLNET_TILE_MODEL_PATH or "xinsir/controlnet-tile-sdxl-1.0"
            self.tile_controlnet = ControlNetModel.from_pretrained(
                cn_path,
                torch_dtype=self.dtype,
                cache_dir=str(settings.MODELS_DIR / "controlnet-tile"),
            )
            base_model = settings.SDXL_PHOTOREAL_MODEL or "RunDiffusion/Juggernaut-XL-v9"
            self.tile_pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
                base_model,
                controlnet=self.tile_controlnet,
                torch_dtype=self.dtype,
                cache_dir=str(settings.MODELS_DIR / "sdxl-photoreal"),
            ).to(self.device)

            if settings.ENABLE_XFORMERS:
                try:
                    self.tile_pipeline.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass

            print("✅ ControlNet Tile SDXL pipeline ready for garment refinement")
        except Exception as e:
            print(f"⚠️ ControlNet Tile init failed ({e}) — using Lanczos fallback upscale")
            self.tile_pipeline = None

    @property
    def available(self) -> bool:
        return self.tile_pipeline is not None or hasattr(self, "_supir_ckpt")

    def _offload(self):
        """Sequential loading for 24GB L4: never leave SDXL resident next to IDM-VTON."""
        if self.tile_pipeline is not None:
            try:
                self.tile_pipeline.to("cpu")
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def refine_garment(
        self,
        result_image: Image.Image,
        garment_image: Image.Image,
        garment_mask: Image.Image,
    ) -> Image.Image:
        """Load SDXL Tile → refine garment region → offload back to CPU."""
        if self.tile_pipeline is None and not hasattr(self, "_supir_ckpt"):
            self._load()
        if self.tile_pipeline is None:
            return result_image
        try:
            self.tile_pipeline.to(self.device)
            return self._refine_garment_region(result_image, garment_image, garment_mask)
        finally:
            self._offload()

    def upscale(
        self,
        result_image: Image.Image,
        garment_image: Image.Image,
        garment_mask: Image.Image,
        target_width: int = 3072,
    ) -> Image.Image:
        if not settings.ENABLE_SUPIR:
            return self._simple_upscale(result_image, target_width)

        refined = self.refine_garment(result_image, garment_image, garment_mask)
        return self._upscale_to_4k(refined, target_width)

    def _refine_garment_region(
        self,
        result: Image.Image,
        garment_flat: Image.Image,
        garment_mask: Image.Image,
    ) -> Image.Image:
        """Inpaint garment region only — flat-lay garment as Tile condition."""
        if self.tile_pipeline is None:
            return result

        w, h = result.size
        mask_arr = np.array(garment_mask.resize((w, h), Image.LANCZOS).convert("L"))
        garment_region = (mask_arr > 128)

        if garment_region.sum() < 100:
            return result

        try:
            # Tile condition from original flat-lay garment (captures exact embroidery)
            tile_cond = garment_flat.convert("RGB").resize((w, h), Image.LANCZOS)

            with torch.no_grad():
                out = self.tile_pipeline(
                    prompt="photorealistic garment texture, embroidery, zari, fine fabric detail",
                    negative_prompt="blurry, distorted, low quality",
                    image=result,
                    control_image=tile_cond,
                    strength=self.GARMENT_DENOISE,
                    num_inference_steps=20,
                    guidance_scale=5.0,
                ).images[0]

            # Composite: only replace garment region
            out_arr = np.array(out)
            orig_arr = np.array(result)
            mask_f = garment_region[..., np.newaxis].astype(np.float32)
            mask_f = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=3)
            blended = (out_arr * mask_f + orig_arr * (1 - mask_f)).astype(np.uint8)
            return Image.fromarray(blended)

        except Exception as e:
            print(f"   ControlNet Tile garment refine failed: {e}")
            return result

    def _upscale_to_4k(self, image: Image.Image, target_width: int) -> Image.Image:
        """SUPIR 4K upscale or high-quality Lanczos fallback."""
        if hasattr(self, "_supir_ckpt") and self._supir_ckpt.exists():
            try:
                return self._run_supir_native(image, target_width)
            except Exception as e:
                print(f"   SUPIR native upscale failed: {e}")

        return self._simple_upscale(image, target_width)

    def _run_supir_native(self, image: Image.Image, target_width: int) -> Image.Image:
        """Hook for native SUPIR inference when full graph is wired."""
        # User provides SUPIR pipeline integration here
        return self._simple_upscale(image, target_width)

    @staticmethod
    def _simple_upscale(image: Image.Image, target_width: int) -> Image.Image:
        w, h = image.size
        if w >= target_width:
            return image
        scale = target_width / w
        new_size = (target_width, int(h * scale))
        return image.resize(new_size, Image.LANCZOS)

    def cleanup(self):
        self.tile_pipeline = None
        self.tile_controlnet = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
