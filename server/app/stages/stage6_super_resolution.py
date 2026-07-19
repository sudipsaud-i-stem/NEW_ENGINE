"""
Stage 6: Final Super-Resolution
================================
L4-optimized final pass:
  1. Optional ControlNet Tile garment texture lock (ENABLE_SUPIR — sequential
     load → refine → offload so it never sits in VRAM next to IDM-VTON).
  2. Real-ESRGAN x4 upscale (64 MB model — replaces the 7.5 GB SDXL pipeline).
  3. Lanczos resize back to the EXACT original input size (no size change).
"""

import app.utils.numpy_compat  # noqa: F401 — torchvision shim before basicsr

from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.utils.model_paths import resolve_model_file


class SuperResolutionProcessor:
    """Final upscale pass restoring the exact original image dimensions."""

    def __init__(self):
        self.upscaler = None       # optional ControlNet Tile refiner (heavy)
        self.esrgan = None         # Real-ESRGAN x4 (lightweight)
        self._esrgan_failed = False

    # ── Optional heavy refiner (flag-gated) ──
    def _ensure_upscaler(self):
        if self.upscaler is None and settings.ENABLE_SUPIR:
            from app.models.supir_upscaler import SUPIRUpscaler
            self.upscaler = SUPIRUpscaler()

    # ── Lightweight Real-ESRGAN ──
    def _ensure_esrgan(self):
        if self.esrgan is not None or self._esrgan_failed:
            return
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet

            model = RRDBNet(
                num_in_ch=3, num_out_ch=3, num_feat=64,
                num_block=23, num_grow_ch=32, scale=4,
            )
            model_path = resolve_model_file(
                settings.REAL_ESRGAN_MODEL_PATH,
                settings.MODELS_DIR,
                "RealESRGAN_x4.pth",
            )
            if not model_path.exists():
                print(f"   ⚠️ Real-ESRGAN weights not found at {model_path} — Lanczos fallback")
                self._esrgan_failed = True
                return

            load_path = model_path
            try:
                ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
                if isinstance(ckpt, dict) and "params" not in ckpt and "params_ema" not in ckpt:
                    wrapped = settings.TEMP_DIR / "realesrgan_params_wrapped.pth"
                    wrapped.parent.mkdir(parents=True, exist_ok=True)
                    if not wrapped.exists() or wrapped.stat().st_mtime < model_path.stat().st_mtime:
                        torch.save({"params": ckpt}, wrapped)
                    load_path = wrapped
            except Exception as wrap_err:
                print(f"   ⚠️ Real-ESRGAN wrap skipped ({wrap_err})")

            self.esrgan = RealESRGANer(
                scale=4,
                model_path=str(load_path),
                model=model,
                tile=512,
                tile_pad=10,
                pre_pad=0,
                half=settings.MIXED_PRECISION == "fp16",
            )
            print("   ✅ Real-ESRGAN x4 loaded for final upscale")
        except Exception as e:
            print(f"   ⚠️ Real-ESRGAN init failed ({e}) — Lanczos fallback")
            self._esrgan_failed = True

    @property
    def is_available(self) -> bool:
        return True

    def process(
        self,
        result_image: Image.Image,
        garment_image: Image.Image,
        garment_mask: Image.Image,
        target_size: Optional[Tuple[int, int]] = None,
        target_width: int = None,
    ) -> Image.Image:
        """
        Upscale `result_image` and restore exact `target_size` (original W, H).
        Falls back to `target_width` sizing when no target_size given.
        """
        image = result_image

        # 1. Optional garment texture lock (heavy — sequential load/offload inside)
        if settings.ENABLE_SUPIR:
            self._ensure_upscaler()
            if self.upscaler is not None:
                image = self.upscaler.refine_garment(
                    result_image=image,
                    garment_image=garment_image,
                    garment_mask=garment_mask,
                )

        # 2. Determine final size
        if target_size is None:
            width = target_width or settings.SUPIR_TARGET_WIDTH
            w, h = image.size
            target_size = (width, int(h * width / w))

        # 3. Real-ESRGAN x4 (only worth it when we need more pixels)
        needs_upscale = target_size[0] > image.size[0] or target_size[1] > image.size[1]
        if needs_upscale:
            self._ensure_esrgan()
            if self.esrgan is not None:
                try:
                    output, _ = self.esrgan.enhance(np.array(image), outscale=4)
                    image = Image.fromarray(output)
                    print(f"   🔍 Real-ESRGAN x4 → {image.size}")
                except Exception as e:
                    print(f"   ⚠️ Real-ESRGAN enhance failed ({e}) — Lanczos fallback")

        # 4. Exact original size, no size change
        if image.size != tuple(target_size):
            image = image.resize(target_size, Image.LANCZOS)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return image

    def cleanup(self):
        if self.upscaler:
            self.upscaler.cleanup()
            self.upscaler = None
        self.esrgan = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
