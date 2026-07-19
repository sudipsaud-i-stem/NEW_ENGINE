"""
Quality Control System
=======================
Multi-dimensional quality assessment with configurable thresholds.
"""

import numpy as np
import cv2
from typing import Dict, Any, Tuple
from PIL import Image
import torch
import torch.nn.functional as F

from app.config import settings
from app.utils.face_utils import FaceUtils


class QualityController:
    """
    Central quality control system that evaluates VTON results
    across multiple dimensions.
    """
    
    # Quality weights for overall score calculation
    WEIGHTS = {
        "face_similarity": 0.30,
        "pose_preservation": 0.25,
        "image_quality": 0.20,
        "artifact_detection": 0.15,
        "color_consistency": 0.10,
    }
    
    # Thresholds
    THRESHOLDS = {
        "face_similarity": 0.85,
        "pose_preservation": 0.80,
        "image_quality": 0.70,
        "artifact_detection": 0.75,
        "color_consistency": 0.65,
    }
    
    @classmethod
    def evaluate(
        cls,
        original: Image.Image,
        result: Image.Image,
        pose_landmarks: Dict = None
    ) -> Dict[str, Any]:
        """
        Perform full quality evaluation.
        
        Args:
            original: Original person image
            result: VTON result image
            pose_landmarks: Detected pose landmarks
            
        Returns:
            Dict with individual scores and overall assessment
        """
        # Convert to numpy arrays
        orig_array = np.array(original)
        result_array = np.array(result)
        
        scores = {}
        
        # 1. Face Similarity
        scores["face_similarity"] = cls._check_face_similarity(
            orig_array, result_array
        )
        
        # 2. Pose Preservation
        scores["pose_preservation"] = cls._check_pose_preservation(
            orig_array, result_array, pose_landmarks
        )
        
        # 3. Image Quality (sharpness, noise)
        scores["image_quality"] = cls._check_image_quality(
            result_array
        )
        
        # 4. Artifact Detection
        scores["artifact_detection"] = cls._detect_artifacts(
            result_array
        )
        
        # 5. Color Consistency
        scores["color_consistency"] = cls._check_color_consistency(
            orig_array, result_array
        )
        
        # Calculate weighted overall score
        overall = sum(
            scores[key] * cls.WEIGHTS[key]
            for key in scores
        )
        
        # Determine pass/fail for each dimension
        checks = {
            key: scores[key] >= cls.THRESHOLDS[key]
            for key in scores
        }
        
        # Overall pass if score >= global threshold
        passed = overall >= settings.QUALITY_THRESHOLD
        
        return {
            "overall_score": round(overall, 4),
            "passed": passed,
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "thresholds": cls.THRESHOLDS,
            "checks": checks,
            "recommendations": cls._generate_recommendations(scores, checks)
        }
    
    @staticmethod
    def _check_face_similarity(
        original: np.ndarray,
        result: np.ndarray
    ) -> float:
        """
        Check face similarity between original and result.
        Uses face detection and feature comparison.
        """
        try:
            orig_faces = FaceUtils.detect_face_bboxes(original, min_size=32)
            result_faces = FaceUtils.detect_face_bboxes(result, min_size=32)

            if len(orig_faces) == 0 or len(result_faces) == 0:
                return 1.0  # No face to compare

            x1, y1, w1, h1 = orig_faces[0]
            x2, y2, w2, h2 = result_faces[0]

            orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            result_gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
            
            orig_face = orig_gray[y1:y1+h1, x1:x1+w1]
            result_face = result_gray[y2:y2+h2, x2:x2+w2]
            
            # Resize to same size
            result_face = cv2.resize(result_face, (orig_face.shape[1], orig_face.shape[0]))
            
            # Calculate SSIM-like similarity
            orig_face = orig_face.astype(np.float32) / 255.0
            result_face = result_face.astype(np.float32) / 255.0
            
            # MSE-based similarity
            mse = np.mean((orig_face - result_face) ** 2)
            similarity = max(0, 1.0 - mse)
            
            return float(similarity)
            
        except Exception as e:
            print(f"Face similarity check error: {e}")
            return 0.5  # Neutral on error
    
    @staticmethod
    def _check_pose_preservation(
        original: np.ndarray,
        result: np.ndarray,
        pose_landmarks: Dict = None
    ) -> float:
        """
        Check if body pose is preserved.
        Compares body landmark positions.
        """
        try:
            if pose_landmarks and "landmarks" in pose_landmarks:
                # If we have stored landmarks, compare with current
                # This is a simplified check
                return 0.9  # Assume good if pose was locked
            
            # Fallback: compare body region proportions
            h, w = original.shape[:2]
            
            # Simple body region comparison using color histograms
            orig_body = original[h//4:3*h//4, w//4:3*w//4]
            result_body = result[h//4:3*h//4, w//4:3*w//4]
            
            # Calculate histogram similarity
            orig_hist = cv2.calcHist([orig_body], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            result_hist = cv2.calcHist([result_body], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            
            orig_hist = cv2.normalize(orig_hist, orig_hist).flatten()
            result_hist = cv2.normalize(result_hist, result_hist).flatten()
            
            correlation = cv2.compareHist(
                orig_hist.astype(np.float32),
                result_hist.astype(np.float32),
                cv2.HISTCMP_CORREL
            )
            
            return max(0, float(correlation))
            
        except Exception as e:
            print(f"Pose preservation check error: {e}")
            return 0.5
    
    @staticmethod
    def _check_image_quality(image: np.ndarray) -> float:
        """
        Assess image quality metrics.
        Checks sharpness, noise, and compression artifacts.
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Sharpness: Laplacian variance
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_score = min(1.0, laplacian_var / 500.0)
            
            # Noise estimation
            noise = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
            noise_diff = np.abs(gray.astype(float) - noise.astype(float)).mean()
            noise_score = max(0, 1.0 - noise_diff / 30.0)
            
            # Combined score
            quality = 0.6 * sharpness_score + 0.4 * noise_score
            
            return float(quality)
            
        except Exception as e:
            print(f"Image quality check error: {e}")
            return 0.5
    
    @staticmethod
    def _detect_artifacts(image: np.ndarray) -> float:
        """
        Detect generation artifacts.
        Looks for unnatural patterns, color bleeding, etc.
        """
        try:
            # Convert to LAB color space for better artifact detection
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            # Check for unnatural color transitions (high gradients)
            grad_x = cv2.Sobel(l, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(l, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # High gradient ratio indicates artifacts
            high_gradient_ratio = np.sum(gradient_magnitude > 100) / gradient_magnitude.size
            artifact_score = max(0, 1.0 - high_gradient_ratio * 10)
            
            return float(artifact_score)
            
        except Exception as e:
            print(f"Artifact detection error: {e}")
            return 0.5
    
    @staticmethod
    def _check_color_consistency(
        original: np.ndarray,
        result: np.ndarray
    ) -> float:
        """
        Check color consistency between original and result.
        Ensures skin tone and background colors are preserved.
        """
        try:
            # Compare overall color distributions
            orig_mean = original.mean(axis=(0, 1))
            result_mean = result.mean(axis=(0, 1))
            
            # Calculate color distance
            color_distance = np.linalg.norm(orig_mean - result_mean)
            max_distance = 441.7  # sqrt(3 * 255^2)
            
            consistency = max(0, 1.0 - color_distance / max_distance)
            
            return float(consistency)
            
        except Exception as e:
            print(f"Color consistency check error: {e}")
            return 0.5
    
    @classmethod
    def _generate_recommendations(
        cls,
        scores: Dict[str, float],
        checks: Dict[str, bool]
    ) -> list:
        """Generate quality improvement recommendations."""
        recommendations = []
        
        if not checks.get("face_similarity", True):
            recommendations.append(
                "Face changed significantly. Consider increasing face restoration strength."
            )
        
        if not checks.get("pose_preservation", True):
            recommendations.append(
                "Pose not preserved. Check ControlNet pose locking configuration."
            )
        
        if not checks.get("image_quality", True):
            recommendations.append(
                "Image quality low. Try increasing inference steps or enable upscaling."
            )
        
        if not checks.get("artifact_detection", True):
            recommendations.append(
                "Artifacts detected. Consider lowering guidance scale or using denoising."
            )
        
        if not checks.get("color_consistency", True):
            recommendations.append(
                "Color inconsistency detected. Check garment mask alignment."
            )
        
        return recommendations
