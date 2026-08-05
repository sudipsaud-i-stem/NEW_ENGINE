"""Stage 2: Pose estimation via YOLOv8-Pose (Ultralytics)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import PipelineConfig

COCO_KEYPOINT_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

SKELETON_EDGES: List[Tuple[str, str]] = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


@dataclass
class PoseResult:
    keypoints: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    confidences: Dict[str, float] = field(default_factory=dict)
    skeleton_edges: List[Tuple[str, str]] = field(default_factory=lambda: list(SKELETON_EDGES))
    person_bbox: Optional[Tuple[int, int, int, int]] = None  # x1,y1,x2,y2


class PoseEstimator:
    """Fast COCO-17 pose estimator using Ultralytics YOLOv8-Pose."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        from ultralytics import YOLO

        self.model = YOLO(self.config.pose_model)

    def estimate(self, image_bgr: np.ndarray, conf: float = 0.25) -> PoseResult:
        results = self.model.predict(image_bgr, verbose=False, conf=conf)
        if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
            return PoseResult()

        # Pick highest-confidence person
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            idx = 0
            bbox = None
        else:
            confs = boxes.conf.cpu().numpy()
            idx = int(np.argmax(confs))
            xyxy = boxes.xyxy[idx].cpu().numpy().astype(int)
            bbox = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))

        kpts = results[0].keypoints.data[idx].cpu().numpy()  # (17, 3)
        keypoints: Dict[str, Tuple[float, float]] = {}
        confidences: Dict[str, float] = {}
        for i, name in enumerate(COCO_KEYPOINT_NAMES):
            x, y, c = kpts[i]
            keypoints[name] = (float(x), float(y))
            confidences[name] = float(c)

        return PoseResult(
            keypoints=keypoints,
            confidences=confidences,
            skeleton_edges=list(SKELETON_EDGES),
            person_bbox=bbox,
        )
