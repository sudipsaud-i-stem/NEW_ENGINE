"""
Zero123 Wrapper
================
Wrapper for Zero123 multi-view generation model.
"""

import torch
import numpy as np
from PIL import Image
from typing import Optional, List

from app.config import settings


class Zero123Wrapper:
    """
    Wrapper for Zero123 novel view synthesis.
    Generates multiple views of a garment.
    """
    
    def __init__(
        self,
        model_path: str = "bennyguo/zero123-diffusers",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None
    ):
        """
        Initialize Zero123 wrapper.
        
        Args:
            model_path: Model identifier
            device: Torch device
            dtype: Data type
        """
        self.model_path = model_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32)
        
        self.pipeline = None
        self.loaded = False
    
    def load(self):
        """Load Zero123 pipeline."""
        if self.loaded:
            return
        
        print("📥 Loading Zero123...")
        
        try:
            from diffusers import DiffusionPipeline
            
            self.pipeline = DiffusionPipeline.from_pretrained(
                self.model_path,
                torch_dtype=self.dtype,
                custom_pipeline="zero123"
            ).to(self.device)
            
            self.loaded = True
            print("✅ Zero123 loaded")
            
        except Exception as e:
            print(f"⚠️ Zero123 load failed: {e}")
            self.pipeline = None
    
    def generate_views(
        self,
        image: Image.Image,
        num_views: int = 4,
        elevation: float = 0
    ) -> List[Image.Image]:
        """
        Generate multiple views.
        
        Args:
            image: Input image
            num_views: Number of views to generate
            elevation: Camera elevation
            
        Returns:
            List of generated views
        """
        if not self.loaded:
            self.load()
        
        if self.pipeline is None:
            return [image]  # Return original as fallback
        
        views = []
        
        # Generate views at different azimuth angles
        for i in range(num_views):
            azimuth = (360 / num_views) * i
            
            try:
                result = self.pipeline(
                    image,
                    num_inference_steps=30,
                    elevation=elevation,
                    azimuth=azimuth
                ).images[0]
                
                views.append(result)
                
            except Exception as e:
                print(f"View generation failed for angle {azimuth}: {e}")
        
        return views if views else [image]
    
    def cleanup(self):
        """Clean up resources."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
