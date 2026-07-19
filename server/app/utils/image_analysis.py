"""Image analysis helpers for pipeline stages."""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any


def analyze_image(image: Image.Image, label: str = "image") -> Dict[str, Any]:
    """Return size, sharpness, and brightness stats for an image."""
    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "label": label,
        "width": image.size[0],
        "height": image.size[1],
        "megapixels": round(image.size[0] * image.size[1] / 1_000_000, 2),
        "sharpness": round(min(1.0, lap_var / 500.0), 3),
        "brightness": round(float(gray.mean()) / 255.0, 3),
        "needs_upscale": max(image.size) < 768,
    }
