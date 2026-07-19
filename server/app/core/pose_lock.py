"""
Pose Locking System
====================
Uses MediaPipe + ControlNet to preserve body pose during VTON generation.
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any, Optional, List

from PIL import Image

from app.config import settings

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


class PoseLockManager:
    """
    Manages pose extraction and preservation using body landmarks.
    """

    KEY_LANDMARKS = {
        "nose": 0,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28,
    }

    def __init__(self):
        self.mediapipe_available = False
        self.mediapipe_backend = "fallback"
        self.mp_pose = None
        self.pose_detector = None
        self.pose_landmarker = None

        self._init_mediapipe()

    def _get_pose_model_path(self) -> Path:
        model_dir = settings.MODELS_DIR / "mediapipe"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "pose_landmarker_lite.task"

        if not model_path.exists() or model_path.stat().st_size == 0:
            try:
                import httpx
                print("   Downloading MediaPipe pose model...")
                with httpx.stream("GET", POSE_MODEL_URL, follow_redirects=True, timeout=120.0) as response:
                    response.raise_for_status()
                    with open(model_path, "wb") as f:
                        for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                            f.write(chunk)
                print(f"   ✓ Pose model saved to {model_path}")
            except Exception as e:
                print(f"   ⚠️ Pose model download failed: {e}")
                raise

        return model_path

    def _init_mediapipe(self):
        """Initialize MediaPipe pose detector (legacy or Tasks API)."""
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions"):
                self.mp_pose = mp.solutions.pose
                self.pose_detector = self.mp_pose.Pose(
                    static_image_mode=True,
                    model_complexity=2,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                )
                self.mediapipe_backend = "legacy"
                self.mediapipe_available = True
                print("✅ MediaPipe pose detector initialized (legacy API)")
                return

            self._init_mediapipe_tasks()

        except ImportError:
            print("⚠️ MediaPipe not available, using fallback pose detection")
            self.mediapipe_available = False
        except Exception as e:
            print(f"⚠️ MediaPipe init failed ({e}), using fallback pose detection")
            self.mediapipe_available = False

    def _init_mediapipe_tasks(self):
        """Initialize MediaPipe Tasks API (mediapipe >= 0.10.14)."""
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        model_path = self._get_pose_model_path()
        base_options = mp_tasks.BaseOptions(model_asset_path=str(model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(options)
        self.mediapipe_backend = "tasks"
        self.mediapipe_available = True
        print("✅ MediaPipe pose detector initialized (Tasks API)")

    def extract_pose(self, image: Image.Image) -> Dict[str, Any]:
        """
        Extract pose landmarks from image.

        Returns:
            Dict with landmarks, skeleton image, and bounding boxes
        """
        img_array = np.array(image)
        h, w = img_array.shape[:2]

        if self.mediapipe_available:
            landmarks = self._extract_mediapipe_pose(img_array)
        else:
            landmarks = self._extract_fallback_pose(img_array)

        skeleton = self._create_skeleton_image(landmarks, w, h)
        body_mask = self._create_body_mask(landmarks, w, h)

        return {
            "landmarks": landmarks,
            "skeleton": skeleton,
            "body_mask": body_mask,
            "image_size": (w, h),
            "has_pose": len(landmarks) > 0,
            "backend": self.mediapipe_backend if self.mediapipe_available else "fallback",
        }

    def _extract_mediapipe_pose(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Extract pose using MediaPipe legacy or Tasks API."""
        if self.mediapipe_backend == "tasks":
            return self._extract_mediapipe_tasks_pose(image)
        return self._extract_mediapipe_legacy_pose(image)

    def _extract_mediapipe_legacy_pose(self, image: np.ndarray) -> List[Dict[str, Any]]:
        landmarks = []

        try:
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image

            results = self.pose_detector.process(image_bgr)

            if results.pose_landmarks:
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    landmarks.append({
                        "id": idx,
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility,
                        "name": self._get_landmark_name(idx),
                    })

        except Exception as e:
            print(f"MediaPipe legacy pose extraction error: {e}")

        return landmarks

    def _extract_mediapipe_tasks_pose(self, image: np.ndarray) -> List[Dict[str, Any]]:
        landmarks = []

        try:
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            results = self.pose_landmarker.detect(mp_image)

            if results.pose_landmarks:
                for idx, landmark in enumerate(results.pose_landmarks[0]):
                    landmarks.append({
                        "id": idx,
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility,
                        "name": self._get_landmark_name(idx),
                    })

        except Exception as e:
            print(f"MediaPipe tasks pose extraction error: {e}")

        return landmarks

    def _extract_fallback_pose(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Fallback pose detection using simple body segmentation."""
        landmarks = []
        h, w = image.shape[:2]

        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

            contours, _ = cv2.findContours(
                skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                largest = max(contours, key=cv2.contourArea)
                x, y, bw, bh = cv2.boundingRect(largest)

                body_landmarks = [
                    (0, x + bw // 2, y + bh // 8),
                    (11, x + bw // 4, y + bh // 4),
                    (12, x + 3 * bw // 4, y + bh // 4),
                    (23, x + bw // 3, y + bh // 2),
                    (24, x + 2 * bw // 3, y + bh // 2),
                ]

                for idx, lx, ly in body_landmarks:
                    landmarks.append({
                        "id": idx,
                        "x": lx / w,
                        "y": ly / h,
                        "z": 0,
                        "visibility": 0.8,
                        "name": self._get_landmark_name(idx),
                    })

        except Exception as e:
            print(f"Fallback pose extraction error: {e}")

        return landmarks

    def _create_skeleton_image(
        self,
        landmarks: List[Dict],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Create OpenPose-style skeleton image."""
        skeleton = np.zeros((height, width, 3), dtype=np.uint8)

        if not landmarks:
            return skeleton

        lm_dict = {lm["id"]: lm for lm in landmarks}

        connections = [
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
            (24, 26), (26, 28),
        ]

        for start_id, end_id in connections:
            if start_id in lm_dict and end_id in lm_dict:
                start = lm_dict[start_id]
                end = lm_dict[end_id]
                pt1 = (int(start["x"] * width), int(start["y"] * height))
                pt2 = (int(end["x"] * width), int(end["y"] * height))
                cv2.line(skeleton, pt1, pt2, (255, 255, 255), 2)

        for lm in landmarks:
            if lm["visibility"] > 0.5:
                x = int(lm["x"] * width)
                y = int(lm["y"] * height)
                cv2.circle(skeleton, (x, y), 4, (0, 255, 0), -1)

        return skeleton

    def _create_body_mask(
        self,
        landmarks: List[Dict],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Create body segmentation mask."""
        mask = np.zeros((height, width), dtype=np.uint8)

        if not landmarks:
            return mask

        lm_dict = {lm["id"]: lm for lm in landmarks}
        torso_points = []

        for idx in [11, 12, 24, 23]:
            if idx in lm_dict:
                x = int(lm_dict[idx]["x"] * width)
                y = int(lm_dict[idx]["y"] * height)
                torso_points.append([x, y])

        if len(torso_points) >= 3:
            torso_points = np.array(torso_points, dtype=np.int32)
            cv2.fillPoly(mask, [torso_points], 255)
            kernel = np.ones((50, 50), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=2)

        return mask

    def _get_landmark_name(self, idx: int) -> str:
        for name, id_val in self.KEY_LANDMARKS.items():
            if id_val == idx:
                return name
        return f"landmark_{idx}"

    def calculate_pose_similarity(
        self,
        pose1: Dict[str, Any],
        pose2: Dict[str, Any],
    ) -> float:
        landmarks1 = pose1.get("landmarks", [])
        landmarks2 = pose2.get("landmarks", [])

        if not landmarks1 or not landmarks2:
            return 0.0

        lm1 = {lm["id"]: lm for lm in landmarks1}
        lm2 = {lm["id"]: lm for lm in landmarks2}
        common_ids = set(lm1.keys()) & set(lm2.keys())

        if not common_ids:
            return 0.0

        distances = []
        for idx in common_ids:
            x1, y1 = lm1[idx]["x"], lm1[idx]["y"]
            x2, y2 = lm2[idx]["x"], lm2[idx]["y"]
            distances.append(np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2))

        avg_distance = np.mean(distances)
        return float(max(0, 1.0 - avg_distance * 2))

    def cleanup(self):
        if self.pose_detector:
            self.pose_detector.close()
        if self.pose_landmarker:
            self.pose_landmarker.close()
