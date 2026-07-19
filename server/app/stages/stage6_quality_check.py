"""
Stage 6: Quality Check
=======================
Multi-dimensional quality assessment with configurable thresholds.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional, List

from app.config import settings
from app.core.quality_control import QualityController


class QualityChecker:
    """
    Quality assessment system that evaluates VTON results
    across multiple dimensions: face similarity, pose preservation,
    image quality, artifacts, and color consistency.
    """
    
    def __init__(self):
        self.controller = QualityController()
    
    def check(
        self,
        original: Image.Image,
        result: Image.Image,
        pose_map: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive quality check.
        
        Args:
            original: Original person image
            result: VTON result image
            pose_map: Optional pose data for comparison
            
        Returns:
            Dict with scores, pass/fail, and recommendations
        """
        # Use the centralized quality controller
        quality_result = self.controller.evaluate(
            original=original,
            result=result,
            pose_landmarks=pose_map
        )
        
        return quality_result
    
    def quick_check(self, result: Image.Image) -> float:
        """
        Quick quality assessment for batch processing.
        
        Args:
            result: VTON result image
            
        Returns:
            float: Quick quality score (0-1)
        """
        result_array = np.array(result)
        
        # Check for common issues
        scores = []
        
        # 1. Check image isn't blank
        std = np.std(result_array)
        if std < 5:
            return 0.0  # Blank image
        scores.append(min(1.0, std / 50.0))
        
        # 2. Check sharpness
        gray = cv2.cvtColor(result_array, cv2.COLOR_RGB2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        scores.append(min(1.0, laplacian_var / 500.0))
        
        # 3. Check color distribution
        mean_color = result_array.mean(axis=(0, 1))
        color_balance = 1.0 - np.std(mean_color) / 128.0
        scores.append(max(0, color_balance))
        
        return float(np.mean(scores))
    
    def check_face_preserved(
        self,
        original: Image.Image,
        result: Image.Image
    ) -> float:
        """
        Check if face was preserved.
        
        Returns:
            float: Face similarity score (0-1)
        """
        orig_array = np.array(original)
        result_array = np.array(result)
        
        return self.controller._check_face_similarity(orig_array, result_array)
    
    def check_pose_preserved(
        self,
        original: Image.Image,
        result: Image.Image,
        pose_data: Optional[Dict] = None
    ) -> float:
        """
        Check if pose was preserved.
        
        Returns:
            float: Pose preservation score (0-1)
        """
        orig_array = np.array(original)
        result_array = np.array(result)
        
        return self.controller._check_pose_preservation(
            orig_array, result_array, pose_data
        )
    
    def detect_generation_artifacts(self, result: Image.Image) -> List[str]:
        """
        Detect common generation artifacts.
        
        Returns:
            List of detected artifact descriptions
        """
        artifacts = []
        result_array = np.array(result)
        
        # Check for color bleeding
        hsv = cv2.cvtColor(result_array, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]
        if np.mean(saturation) > 200:
            artifacts.append("High saturation - possible color bleeding")
        
        # Check for repeated patterns (common in bad generations)
        gray = cv2.cvtColor(result_array, cv2.COLOR_RGB2GRAY)
        
        # Check for blur in regions that should be sharp
        edges = cv2.Canny(gray, 100, 200)
        edge_ratio = np.sum(edges > 0) / edges.size
        if edge_ratio < 0.01:
            artifacts.append("Image too smooth - possible over-blurring")
        
        return artifacts
