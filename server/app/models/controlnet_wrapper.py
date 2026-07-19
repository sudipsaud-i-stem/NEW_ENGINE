"""
ControlNet Wrapper
===================
Wrapper for ControlNet models used in pose locking.
"""

import torch
import numpy as np
from PIL import Image
from typing import Optional, Dict, Any

from app.config import settings


class ControlNetWrapper:
    """
    Wrapper for ControlNet OpenPose model.
    Provides pose-conditioned image generation.
    """
    
    def __init__(
        self,
        model_path: str = "",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None
    ):
        """
        Initialize ControlNet wrapper.
        
        Args:
            model_path: Path to ControlNet model
            device: Torch device
            dtype: Data type
        """
        self.model_path = model_path or settings.CONTROLNET_MODEL_PATH
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32)
        
        self.controlnet = None
        self.loaded = False
    
    def load(self):
        """Load ControlNet model."""
        if self.loaded:
            return
        
        print("📥 Loading ControlNet...")
        
        try:
            from diffusers import ControlNetModel
            
            model_id = self.model_path if self.model_path.exists() else "lllyasviel/control_v11p_sd15_openpose"
            
            self.controlnet = ControlNetModel.from_pretrained(
                model_id,
                torch_dtype=self.dtype
            ).to(self.device)
            
            self.loaded = True
            print("✅ ControlNet loaded")
            
        except Exception as e:
            print(f"⚠️ ControlNet load failed: {e}")
            self.controlnet = None
    
    def process_pose(self, pose_image: np.ndarray) -> torch.Tensor:
        """
        Process pose image for conditioning.
        
        Args:
            pose_image: OpenPose skeleton image
            
        Returns:
            torch.Tensor: Conditioning tensor
        """
        if not self.loaded:
            self.load()
        
        # Convert to tensor
        if isinstance(pose_image, np.ndarray):
            pose_pil = Image.fromarray(pose_image).convert("RGB")
        else:
            pose_pil = pose_image
        
        # Preprocess for ControlNet
        import torchvision.transforms as T
        
        transform = T.Compose([
            T.Resize(512),
            T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])
        
        pose_tensor = transform(pose_pil).unsqueeze(0).to(self.device)
        
        return pose_tensor
    
    def cleanup(self):
        """Clean up resources."""
        if self.controlnet is not None:
            del self.controlnet
            self.controlnet = None
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
