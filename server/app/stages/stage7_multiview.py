"""
Stage 7: Multi-View Generation
===============================
Zero123 novel views (front/left/right/back) + result gallery.
"""

import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Optional
from pathlib import Path

from app.config import settings


ZERO123_MODELS = [
    "bennyguo/zero123-xl-diffusers",
    "bennyguo/stable-zero123",
]


class MultiViewGenerator:
    """Generates Zero123 novel views and a debug result gallery."""

    def __init__(self):
        self.zero123 = None
        self.zero123_name = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if settings.ENABLE_MULTIVIEW:
            print("ℹ️ Multi-view: Zero123 novel views + result gallery")

    def _load_zero123(self) -> bool:
        if self.zero123 is not None:
            return True
        try:
            from diffusers import DiffusionPipeline
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            for model_id in ZERO123_MODELS:
                try:
                    print(f"📥 Loading Zero123 from {model_id}...")
                    self.zero123 = DiffusionPipeline.from_pretrained(
                        model_id,
                        torch_dtype=dtype,
                        trust_remote_code=True,
                    ).to(self.device)
                    self.zero123_name = model_id
                    print(f"✅ Zero123 loaded: {model_id}")
                    return True
                except Exception as e:
                    print(f"   Zero123 {model_id} failed: {e}")
            return False
        except ImportError:
            print("⚠️ diffusers not available for Zero123")
            return False

    def generate(
        self,
        result_image: Image.Image,
        person_image: Image.Image,
        output_dir: Path,
        job_id: str,
        debug_images: Dict[str, Image.Image] = None,
        keep_mask: Image.Image = None,
    ) -> List[str]:
        views = []
        debug_images = debug_images or {}

        try:
            views.append(self._save_view(result_image, output_dir, job_id, "result"))
            views.append(self._save_view(
                self._side_by_side(person_image, result_image),
                output_dir, job_id, "compare",
            ))

            if self._load_zero123():
                zviews = self._generate_zero123_views(result_image, output_dir, job_id)
                views.extend(zviews)
            else:
                print("⚠️ Zero123 unavailable — skipping novel views")

            for name, key in [
                ("human_parsing", "human_parsing"),
                ("openpose", "openpose_skeleton"),
                ("densepose", "densepose"),
                ("inpaint_mask", "inpaint_mask"),
            ]:
                img = debug_images.get(key)
                if img is not None:
                    views.append(self._save_view(img, output_dir, job_id, name))
            if keep_mask is not None:
                views.append(self._save_view(keep_mask, output_dir, job_id, "keep_mask"))

        except Exception as e:
            print(f"Multi-view generation error: {e}")

        return views

    def _generate_zero123_views(
        self,
        image: Image.Image,
        output_dir: Path,
        job_id: str,
    ) -> List[str]:
        views = []
        img = image.convert("RGB").resize((256, 256), Image.LANCZOS)

        angles = [
            ("front", 0),
            ("left_side", 90),
            ("right_side", -90),
            ("back", 180),
        ]

        for view_name, azimuth in angles:
            try:
                with torch.no_grad():
                    out = self.zero123(
                        img,
                        num_inference_steps=28,
                        elevation=5,
                        azimuth=azimuth,
                    )
                result = out.images[0] if hasattr(out, "images") else out[0]
                views.append(self._save_view(result, output_dir, job_id, f"mv_{view_name}"))
                print(f"   ✅ Zero123 view: {view_name}")
            except TypeError:
                try:
                    with torch.no_grad():
                        out = self.zero123(
                            img,
                            num_inference_steps=28,
                        )
                    result = out.images[0]
                    views.append(self._save_view(result, output_dir, job_id, f"mv_{view_name}"))
                except Exception as e:
                    print(f"   Zero123 {view_name} failed: {e}")
            except Exception as e:
                print(f"   Zero123 {view_name} failed: {e}")

        return views

    def _side_by_side(self, original: Image.Image, result: Image.Image) -> Image.Image:
        target_h = result.size[1]
        orig = original.convert("RGB")
        if orig.size[1] != target_h:
            ratio = target_h / orig.size[1]
            orig = orig.resize((int(orig.size[0] * ratio), target_h), Image.LANCZOS)
        res = result.convert("RGB")
        gap = 8
        canvas = Image.new("RGB", (orig.size[0] + gap + res.size[0], target_h), (20, 24, 32))
        canvas.paste(orig, (0, 0))
        canvas.paste(res, (orig.size[0] + gap, 0))
        return canvas

    def _save_view(self, image: Image.Image, output_dir: Path, job_id: str, name: str) -> str:
        path = output_dir / f"{job_id}_view_{name}.png"
        image.save(path)
        return str(path)

    def cleanup(self):
        if self.zero123 is not None:
            del self.zero123
            self.zero123 = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
