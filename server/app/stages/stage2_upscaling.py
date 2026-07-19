"""
Stage 2: Image Upscaling
=========================
Enhances image quality before VTON processing using Real-ESRGAN.
"""

import app.utils.numpy_compat  # noqa: F401 — before basicsr import

import torch
import numpy as np
from PIL import Image
from typing import Optional

from app.config import settings
from app.utils.model_paths import resolve_model_file


class ImageUpscaler:
    """
    Upscale and enhance images for better VTON quality.
    Uses Real-ESRGAN or bicubic fallback.
    """
    
    def __init__(self, scale: int = 2, model_name: str = "RealESRGAN_x4plus"):
        """
        Initialize upscaler.
        
        Args:
            scale: Upscaling factor (2 or 4)
            model_name: Real-ESRGAN model variant
        """
        self.scale = scale
        self.model_name = model_name
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._load_model()
    
    def _load_model(self):
        """Load Real-ESRGAN model."""
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            
            # RealESRGAN_x4 weights are a 4x model — network scale must be 4
            # regardless of the requested output scale (outscale handles that).
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=4
            )
            
            model_path = resolve_model_file(
                settings.REAL_ESRGAN_MODEL_PATH,
                settings.MODELS_DIR,
                "RealESRGAN_x4.pth",
            )
            
            if model_path.exists():
                # RealESRGANer expects {"params": state_dict}; HF raw dumps are bare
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

                self.model = RealESRGANer(
                    scale=4,
                    model_path=str(load_path),
                    model=model,
                    tile=512,
                    tile_pad=10,
                    pre_pad=0,
                    half=settings.MIXED_PRECISION == "fp16"
                )
                print(f"✅ Real-ESRGAN loaded: {model_path}")
            else:
                print(f"⚠️ Real-ESRGAN model not found at {model_path}, using bicubic")
                self.model = None
                
        except ImportError:
            print("⚠️ Real-ESRGAN not available, using bicubic upscaling")
            self.model = None
        except Exception as e:
            print(f"⚠️ Failed to load Real-ESRGAN: {e}")
            self.model = None
    
    def enhance(self, image: Image.Image, target_size: Optional[int] = None) -> Image.Image:
        """
        Enhance image quality.
        
        Args:
            image: Input PIL Image
            target_size: Optional target max dimension
            
        Returns:
            Enhanced PIL Image
        """
        # If image already large enough, skip upscaling (IDM-VTON resizes to 768x1024)
        max_dim = max(image.size)
        if max_dim >= 768:
            return image
        
        # Upscale using Real-ESRGAN if available
        if self.model is not None:
            try:
                img_array = np.array(image)
                output, _ = self.model.enhance(img_array, outscale=self.scale)
                result = Image.fromarray(output)
                
                # Resize if target size specified
                if target_size and max(result.size) > target_size:
                    result.thumbnail((target_size, target_size), Image.LANCZOS)
                
                return result
                
            except Exception as e:
                print(f"Real-ESRGAN failed: {e}, using bicubic")
        
        # Fallback: bicubic upscaling
        return self._bicubic_upscale(image, target_size)
    
    def _bicubic_upscale(
        self,
        image: Image.Image,
        target_size: Optional[int] = None
    ) -> Image.Image:
        """Bicubic upscaling fallback."""
        if target_size:
            new_size = (target_size, target_size)
        else:
            w, h = image.size
            new_size = (w * self.scale, h * self.scale)
        
        return image.resize(new_size, Image.LANCZOS)
    
    def enhance_garment(self, image: Image.Image, min_dim: int = 768) -> Image.Image:
        """Upscale garment for clearer IP-Adapter texture transfer."""
        w, h = image.size
        max_dim = max(w, h)
        if max_dim >= min_dim:
            return image

        scale = min_dim / max_dim
        new_size = (int(w * scale), int(h * scale))
        upscaled = image.resize(new_size, Image.LANCZOS)

        if self.model is not None and max_dim < 512:
            try:
                arr = np.array(upscaled)
                output, _ = self.model.enhance(arr, outscale=1)
                return Image.fromarray(output)
            except Exception:
                pass

        return upscaled
    
    def cleanup(self):
        """Clean up resources."""
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
