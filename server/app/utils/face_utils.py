"""
Face Detection & Processing Utilities
======================================
Helper functions for face detection, alignment, and comparison.
"""

import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional


class FaceUtils:
    """
    Utility functions for face-related operations.
    """
    
    # MediaPipe face landmark indices
    FACE_LANDMARKS = {
        "left_eye": [33, 133, 157, 158, 159, 160, 161, 246],
        "right_eye": [362, 263, 384, 385, 386, 387, 388, 466],
        "nose": [1, 2, 98, 327, 168, 6, 197, 195, 5, 4],
        "mouth": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375],
        "jaw": [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361],
        "left_eyebrow": [46, 53, 52, 65, 55],
        "right_eyebrow": [285, 295, 282, 283, 276],
        "contour": [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ],
    }
    
    @staticmethod
    def detect_face_bboxes(image: np.ndarray, min_size: int = 64) -> List[Tuple[int, int, int, int]]:
        """
        Detect face bounding boxes (x, y, w, h) in an RGB image.

        Uses Haar cascades on OpenCV 4 and MediaPipe on OpenCV 5+ where
        CascadeClassifier was removed.
        """
        if image.ndim != 3:
            return []

        h, w = image.shape[:2]

        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            try:
                from pathlib import Path

                haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                # opencv-python-headless sometimes ships without cascade XML files
                if haar_path.is_file():
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                    face_cascade = cv2.CascadeClassifier(str(haar_path))
                    detections = face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=5,
                        minSize=(min_size, min_size),
                    )
                    if len(detections) > 0:
                        return [(int(x), int(y), int(fw), int(fh)) for x, y, fw, fh in detections]
            except Exception:
                pass

        try:
            import mediapipe as mp

            with mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.5
            ) as detector:
                result = detector.process(image)
                if not result.detections:
                    return []

                boxes = []
                for det in result.detections:
                    box = det.location_data.relative_bounding_box
                    x = max(0, int(box.xmin * w))
                    y = max(0, int(box.ymin * h))
                    fw = max(1, int(box.width * w))
                    fh = max(1, int(box.height * h))
                    if fw >= min_size and fh >= min_size:
                        boxes.append((x, y, fw, fh))
                return boxes
        except Exception:
            return []

    @staticmethod
    def detect_faces_cv2(image: np.ndarray) -> List[Dict]:
        """
        Detect faces using OpenCV Haar Cascade or MediaPipe fallback.
        
        Args:
            image: RGB image array
            
        Returns:
            List of face dictionaries with 'bbox' and 'confidence'
        """
        faces = []
        for bbox in FaceUtils.detect_face_bboxes(image):
            x, y, fw, fh = bbox
            faces.append({
                "bbox": bbox,
                "confidence": 1.0,
                "landmarks": None,
            })
        return faces
    
    @staticmethod
    def detect_faces_dnn(image: np.ndarray) -> List[Dict]:
        """
        Detect faces using OpenCV DNN (more accurate).
        
        Args:
            image: RGB image array
            
        Returns:
            List of face dictionaries
        """
        # DNN face detector paths (need to download models)
        model_file = "res10_300x300_ssd_iter_140000.caffemodel"
        config_file = "deploy.prototxt"
        
        # Check if models exist
        import os
        model_path = os.path.join("models", model_file)
        config_path = os.path.join("models", config_file)
        
        if not os.path.exists(model_path):
            # Fallback to Haar
            return FaceUtils.detect_faces_cv2(image)
        
        net = cv2.dnn.readNetFromCaffe(config_path, model_path)
        
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            1.0, (300, 300), [104.0, 177.0, 123.0]
        )
        
        net.setInput(blob)
        detections = net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                faces.append({
                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                    "confidence": float(confidence),
                    "landmarks": None
                })
        
        return faces
    
    @staticmethod
    def align_face(
        image: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        output_size: int = 256
    ) -> np.ndarray:
        """
        Crop and align face region.
        
        Args:
            image: Source image
            face_bbox: (x, y, w, h) bounding box
            output_size: Output face size
            
        Returns:
            np.ndarray: Aligned face image
        """
        x, y, w, h = face_bbox
        
        # Add margin
        margin = int(0.3 * w)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)
        
        # Crop
        face_crop = image[y1:y2, x1:x2]
        
        # Resize
        face_resized = cv2.resize(face_crop, (output_size, output_size))
        
        return face_resized
    
    @staticmethod
    def calculate_face_similarity(
        face1: np.ndarray,
        face2: np.ndarray
    ) -> float:
        """
        Calculate similarity between two face images.
        
        Args:
            face1: First face image
            face2: Second face image
            
        Returns:
            float: Similarity score (0-1)
        """
        # Resize to same size
        face1 = cv2.resize(face1, (128, 128))
        face2 = cv2.resize(face2, (128, 128))
        
        # Convert to grayscale
        gray1 = cv2.cvtColor(face1, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gray2 = cv2.cvtColor(face2, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        
        # Calculate SSIM-like similarity
        mu1 = gray1.mean()
        mu2 = gray2.mean()
        sigma1 = gray1.std()
        sigma2 = gray2.std()
        sigma12 = ((gray1 - mu1) * (gray2 - mu2)).mean()
        
        ssim = (2 * mu1 * mu2 + 0.01) * (2 * sigma12 + 0.03) / \
               ((mu1**2 + mu2**2 + 0.01) * (sigma1**2 + sigma2**2 + 0.03))
        
        return float(ssim)
    
    @staticmethod
    def extract_face_embedding(face_image: np.ndarray) -> np.ndarray:
        """
        Extract face embedding vector.
        Simple implementation using histogram features.
        For production, use InsightFace or deep learning model.
        
        Args:
            face_image: Face image
            
        Returns:
            np.ndarray: Feature embedding
        """
        # Resize
        face = cv2.resize(face_image, (128, 128))
        
        # Convert to LAB color space
        lab = cv2.cvtColor(face, cv2.COLOR_RGB2LAB)
        
        # Calculate histograms for each channel
        features = []
        for i in range(3):
            hist = cv2.calcHist([lab], [i], None, [16], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)
        
        # Add LBP features for texture
        gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
        lbp = FaceUtils._local_binary_pattern(gray)
        lbp_hist = cv2.calcHist([lbp], [0], None, [16], [0, 16]).flatten()
        lbp_hist = cv2.normalize(lbp_hist, lbp_hist).flatten()
        features.extend(lbp_hist)
        
        return np.array(features, dtype=np.float32)
    
    @staticmethod
    def _local_binary_pattern(image: np.ndarray, radius: int = 1) -> np.ndarray:
        """
        Calculate Local Binary Pattern for texture analysis.
        
        Args:
            image: Grayscale image
            radius: LBP radius
            
        Returns:
            np.ndarray: LBP image
        """
        h, w = image.shape
        lbp = np.zeros((h - 2 * radius, w - 2 * radius), dtype=np.uint8)
        
        for i in range(radius, h - radius):
            for j in range(radius, w - radius):
                center = image[i, j]
                binary = []
                
                # 8 neighbors
                for di, dj in [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                               (1, 1), (1, 0), (1, -1), (0, -1)]:
                    if image[i + di, j + dj] >= center:
                        binary.append(1)
                    else:
                        binary.append(0)
                
                # Convert to decimal
                lbp[i - radius, j - radius] = sum(b << (7 - idx) for idx, b in enumerate(binary))
        
        return lbp
    
    @staticmethod
    def create_face_mask(
        image: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        feather_radius: int = 20
    ) -> np.ndarray:
        """
        Create feathered mask for face region.
        
        Args:
            image: Source image
            face_bbox: Face bounding box
            feather_radius: Feathering radius
            
        Returns:
            np.ndarray: Mask image (0-255)
        """
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        
        x, y, bw, bh = face_bbox
        
        # Fill face region
        mask[y:y+bh, x:x+bw] = 1.0
        
        # Apply Gaussian blur for feathering
        mask = cv2.GaussianBlur(mask, (feather_radius*2+1, feather_radius*2+1), 0)
        
        return (mask * 255).astype(np.uint8)
    
    @staticmethod
    def blend_faces(
        target_image: np.ndarray,
        source_face: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        blend_strength: float = 0.8
    ) -> np.ndarray:
        """
        Blend source face into target image.
        
        Args:
            target_image: Target image to modify
            source_face: Face to blend in
            face_bbox: Where to place the face
            blend_strength: Blending factor
            
        Returns:
            np.ndarray: Blended image
        """
        x, y, w, h = face_bbox
        
        # Resize source face to fit
        source_resized = cv2.resize(source_face, (w, h))
        
        # Create mask
        mask = FaceUtils.create_face_mask(target_image, face_bbox, feather_radius=15)
        mask = mask[y:y+h, x:x+w].astype(np.float32) / 255.0
        mask_3ch = np.stack([mask] * 3, axis=-1)
        
        # Blend
        roi = target_image[y:y+h, x:x+w].astype(np.float32)
        source_f = source_resized.astype(np.float32)
        
        blended = roi * (1 - mask_3ch * blend_strength) + source_f * (mask_3ch * blend_strength)
        target_image[y:y+h, x:x+w] = blended.astype(np.uint8)
        
        return target_image
