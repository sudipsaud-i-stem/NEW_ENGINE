"""
Image Processing Utilities
===========================
Common image processing functions for the VTON pipeline.
"""

import io
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from typing import Tuple, Optional, Union


class ImageProcessor:
    """
    Utility class for common image processing operations.
    """
    
    @staticmethod
    def resize_with_padding(
        image: Image.Image,
        target_size: Tuple[int, int],
        fill_color: Tuple[int, int, int] = (255, 255, 255)
    ) -> Image.Image:
        """
        Resize image to target size with padding to maintain aspect ratio.
        
        Args:
            image: Input image
            target_size: (width, height) target dimensions
            fill_color: Padding fill color
            
        Returns:
            PIL Image: Resized image with padding
        """
        target_w, target_h = target_size
        img_w, img_h = image.size
        
        # Calculate scale to fit within target
        scale = min(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        
        # Resize
        resized = image.resize((new_w, new_h), Image.LANCZOS)
        
        # Create padded image
        result = Image.new(image.mode, target_size, fill_color)
        
        # Center the resized image
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        result.paste(resized, (x_offset, y_offset))
        
        return result
    
    @staticmethod
    def center_crop(
        image: Image.Image,
        crop_size: Tuple[int, int]
    ) -> Image.Image:
        """
        Center crop image to specified size.
        
        Args:
            image: Input image
            crop_size: (width, height) crop dimensions
            
        Returns:
            PIL Image: Center cropped image
        """
        img_w, img_h = image.size
        crop_w, crop_h = crop_size
        
        left = (img_w - crop_w) // 2
        top = (img_h - crop_h) // 2
        right = left + crop_w
        bottom = top + crop_h
        
        return image.crop((left, top, right, bottom))
    
    @staticmethod
    def enhance_contrast(image: Image.Image, factor: float = 1.2) -> Image.Image:
        """Enhance image contrast."""
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)
    
    @staticmethod
    def enhance_sharpness(image: Image.Image, factor: float = 1.5) -> Image.Image:
        """Enhance image sharpness."""
        enhancer = ImageEnhance.Sharpness(image)
        return enhancer.enhance(factor)
    
    @staticmethod
    def enhance_color(image: Image.Image, factor: float = 1.1) -> Image.Image:
        """Enhance color saturation."""
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(factor)
    
    @staticmethod
    def denoise(image: Image.Image) -> Image.Image:
        """Apply denoising filter."""
        return image.filter(ImageFilter.MedianFilter(size=3))
    
    @staticmethod
    def remove_background_simple(image: Image.Image) -> Image.Image:
        """
        Simple background removal using color thresholding.
        Basic implementation - for production use rembg or similar.
        
        Args:
            image: Input image
            
        Returns:
            PIL Image: Image with alpha channel
        """
        img_array = np.array(image)
        
        # Convert to HSV
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Detect white/light background
        lower = np.array([0, 0, 200])
        upper = np.array([180, 30, 255])
        
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.bitwise_not(mask)  # Invert to keep non-background
        
        # Refine mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Apply mask as alpha channel
        rgba = cv2.cvtColor(img_array, cv2.COLOR_RGB2RGBA)
        rgba[:, :, 3] = mask
        
        return Image.fromarray(rgba)
    
    @staticmethod
    def get_dominant_colors(image: Image.Image, n_colors: int = 5) -> list:
        """
        Extract dominant colors from image.
        
        Args:
            image: Input image
            n_colors: Number of colors to extract
            
        Returns:
            list: List of RGB color tuples
        """
        # Resize for faster processing
        small = image.resize((150, 150))
        img_array = np.array(small)
        
        # Reshape for K-means
        pixels = img_array.reshape(-1, 3).astype(np.float32)
        
        # K-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, n_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        
        # Count occurrences
        _, counts = np.unique(labels, return_counts=True)
        
        # Sort by frequency
        colors = sorted(
            zip(centers, counts),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [tuple(map(int, c[0])) for c in colors]
    
    @staticmethod
    def create_thumbnail(
        image: Image.Image,
        size: Tuple[int, int] = (256, 256)
    ) -> Image.Image:
        """Create thumbnail maintaining aspect ratio."""
        thumb = image.copy()
        thumb.thumbnail(size, Image.LANCZOS)
        return thumb
    
    @staticmethod
    def image_to_bytes(
        image: Image.Image,
        format: str = "PNG",
        quality: int = 95
    ) -> bytes:
        """
        Convert PIL Image to bytes.
        
        Args:
            image: PIL Image
            format: Output format
            quality: JPEG quality (if applicable)
            
        Returns:
            bytes: Image data
        """
        buffer = io.BytesIO()
        
        if format.upper() == "JPEG":
            # Convert RGBA to RGB for JPEG
            if image.mode == "RGBA":
                image = image.convert("RGB")
            image.save(buffer, format=format, quality=quality)
        else:
            image.save(buffer, format=format)
        
        return buffer.getvalue()
    
    @staticmethod
    def bytes_to_image(data: bytes) -> Image.Image:
        """Convert bytes to PIL Image."""
        buffer = io.BytesIO(data)
        return Image.open(buffer).convert("RGB")
    
    @staticmethod
    def calculate_psnr(
        image1: Image.Image,
        image2: Image.Image
    ) -> float:
        """
        Calculate Peak Signal-to-Noise Ratio between two images.
        
        Args:
            image1: First image
            image2: Second image
            
        Returns:
            float: PSNR value in dB
        """
        arr1 = np.array(image1).astype(np.float32)
        arr2 = np.array(image2).astype(np.float32)
        
        # Ensure same size
        min_h = min(arr1.shape[0], arr2.shape[0])
        min_w = min(arr1.shape[1], arr2.shape[1])
        arr1 = arr1[:min_h, :min_w]
        arr2 = arr2[:min_h, :min_w]
        
        mse = np.mean((arr1 - arr2) ** 2)
        
        if mse == 0:
            return float('inf')
        
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        return float(psnr)
