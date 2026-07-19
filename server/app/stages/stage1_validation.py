"""
Stage 1: Input Validation
==========================
Validates input images for quality, format, and content requirements.
"""

import numpy as np
from PIL import Image
from typing import Tuple, Optional


class InputValidator:
    """
    Validates input images before processing.
    Checks dimensions, format, content quality, and garment category.
    """
    
    # Validation constants
    MIN_DIMENSION = 256
    MAX_DIMENSION = 4096
    MIN_GARMENT_DIMENSION = 128
    SUPPORTED_CATEGORIES = ["upper_body", "lower_body", "dresses", "saree", "lehenga"]
    
    def __init__(self):
        self.validation_errors = []
    
    def validate(
        self,
        person_img: Image.Image,
        garment_img: Image.Image,
        category: str = "upper_body"
    ) -> bool:
        """
        Run all validation checks.
        
        Args:
            person_img: Person photo (PIL Image)
            garment_img: Garment photo (PIL Image)
            category: Garment category
            
        Returns:
            bool: True if all validations pass
            
        Raises:
            ValueError: If validation fails with details
        """
        self.validation_errors = []
        
        # Check person image
        self._validate_person_image(person_img)
        
        # Check garment image
        self._validate_garment_image(garment_img)
        
        # Check category
        self._validate_category(category)
        
        # Check compatibility
        self._validate_compatibility(person_img, garment_img)
        
        if self.validation_errors:
            error_msg = "\n".join(self.validation_errors)
            raise ValueError(f"Validation failed:\n{error_msg}")
        
        return True
    
    def _validate_person_image(self, image: Image.Image):
        """Validate person image requirements."""
        # Check image loaded
        if image is None:
            self.validation_errors.append("Person image is None")
            return
        
        width, height = image.size
        
        # Check minimum dimensions
        if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
            self.validation_errors.append(
                f"Person image too small: {width}x{height}. "
                f"Minimum: {self.MIN_DIMENSION}x{self.MIN_DIMENSION}"
            )
        
        # Check maximum dimensions
        if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
            self.validation_errors.append(
                f"Person image too large: {width}x{height}. "
                f"Maximum: {self.MAX_DIMENSION}x{self.MAX_DIMENSION}"
            )
        
        # Check aspect ratio is reasonable
        aspect_ratio = width / height
        if aspect_ratio < 0.3 or aspect_ratio > 3.0:
            self.validation_errors.append(
                f"Person image aspect ratio unusual: {aspect_ratio:.2f}"
            )
        
        # Check image mode
        if image.mode not in ["RGB", "RGBA", "L"]:
            self.validation_errors.append(
                f"Unsupported person image mode: {image.mode}"
            )
        
        # Check image isn't blank (all one color)
        img_array = np.array(image)
        if np.std(img_array) < 5:
            self.validation_errors.append(
                "Person image appears blank or uniform color"
            )
        
        # Check image has content (not mostly one color)
        unique_colors = len(np.unique(img_array.reshape(-1, img_array.shape[-1]), axis=0))
        if unique_colors < 100:
            self.validation_errors.append(
                f"Person image has too few colors ({unique_colors}). May be corrupted."
            )
    
    def _validate_garment_image(self, image: Image.Image):
        """Validate garment image requirements."""
        if image is None:
            self.validation_errors.append("Garment image is None")
            return
        
        width, height = image.size
        
        # Check minimum dimensions
        if width < self.MIN_GARMENT_DIMENSION or height < self.MIN_GARMENT_DIMENSION:
            self.validation_errors.append(
                f"Garment image too small: {width}x{height}. "
                f"Minimum: {self.MIN_GARMENT_DIMENSION}x{self.MIN_GARMENT_DIMENSION}"
            )
        
        # Check maximum dimensions
        if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
            self.validation_errors.append(
                f"Garment image too large: {width}x{height}"
            )
        
        # Check image mode
        if image.mode not in ["RGB", "RGBA", "L"]:
            self.validation_errors.append(
                f"Unsupported garment image mode: {image.mode}"
            )
        
        # Check image has content
        img_array = np.array(image)
        if np.std(img_array) < 3:
            self.validation_errors.append(
                "Garment image appears blank or uniform color"
            )
    
    def _validate_category(self, category: str):
        """Validate garment category."""
        if category not in self.SUPPORTED_CATEGORIES:
            self.validation_errors.append(
                f"Unsupported category: '{category}'. "
                f"Supported: {', '.join(self.SUPPORTED_CATEGORIES)}"
            )
    
    def _validate_compatibility(
        self,
        person_img: Image.Image,
        garment_img: Image.Image
    ):
        """Check compatibility between images."""
        # Check both images loaded
        if person_img is None or garment_img is None:
            return
        
        # Warn if garment is larger than person
        p_w, p_h = person_img.size
        g_w, g_h = garment_img.size
        
        if g_w > p_w * 2 or g_h > p_h * 2:
            print(
                f"   ⚠️ Garment ({g_w}x{g_h}) larger than person ({p_w}x{p_h}) — continuing anyway"
            )
