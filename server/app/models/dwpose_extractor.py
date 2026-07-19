"""
Pose Extractor
==============
Produces OpenPose-compatible keypoints + skeleton for IDM-VTON mask geometry.

Priority:
  1. MediaPipe Pose (reliable, always available here)
  2. controlnet_aux DWposeDetector (optional; needs YOLO/RTMPose weights)
  3. Bundled IDM-VTON OpenPose

Blank skeletons were regenerating arms badly — that is the raised-arm failure mode.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import settings

VENDOR_ROOT = Path(__file__).resolve().parent.parent / "third_party" / "idm_vton"

# MediaPipe Pose landmark indices → OpenPose BODY_18
# OpenPose: 0 nose, 1 neck, 2 Rshoulder, 3 Relbow, 4 Rwrist,
#           5 Lshoulder, 6 Lelbow, 7 Lwrist, 8 Rhip, 9 Rknee, 10 Rankle,
#           11 Lhip, 12 Lknee, 13 Lankle, 14 Reye, 15 Leye, 16 Rear, 17 Lear
_MP_TO_OP = {
    0: 0,    # nose
    2: 14,   # right eye
    5: 15,   # left eye
    7: 16,   # right ear
    8: 17,   # left ear
    11: 5,   # left shoulder
    12: 2,   # right shoulder
    13: 6,   # left elbow
    14: 3,   # right elbow
    15: 7,   # left wrist
    16: 4,   # right wrist
    23: 11,  # left hip
    24: 8,   # right hip
    25: 12,  # left knee
    26: 9,   # right knee
    27: 13,  # left ankle
    28: 10,  # right ankle
}

_OP_BONES = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (0, 1), (0, 14), (0, 15), (14, 16), (15, 17),
]


def _ensure_vendor_path():
    vendor = str(VENDOR_ROOT)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


@contextmanager
def _vendor_cwd():
    prev = os.getcwd()
    try:
        os.chdir(VENDOR_ROOT)
        yield
    finally:
        os.chdir(prev)


class DWPoseExtractor:
    """Extract OpenPose-compatible skeleton (MediaPipe primary)."""

    def __init__(self):
        self.detector = None
        self._openpose = None
        self._backend = "none"
        self._init()

    def _init(self):
        # 1) MediaPipe — works without extra weights
        try:
            import mediapipe as mp  # noqa: F401

            self._backend = "mediapipe"
            print("[VTON] Pose backend: MediaPipe")
            return
        except Exception as e:
            print(f"[VTON] MediaPipe Pose unavailable ({e})")

        # 2) DWPose (optional weights)
        try:
            from controlnet_aux import DWposeDetector

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.detector = DWposeDetector(device=device)
            self._backend = "dwpose"
            print("[VTON] Pose backend: DWPose")
            return
        except Exception as e:
            print(f"[VTON] DWPose init skipped ({e})")

        # 3) Bundled OpenPose
        try:
            _ensure_vendor_path()
            with _vendor_cwd():
                from preprocess.openpose.run_openpose import OpenPose

                gpu_id = settings.CUDA_DEVICE if torch.cuda.is_available() else 0
                self._openpose = OpenPose(gpu_id=gpu_id)
                self._backend = "openpose"
                print("[VTON] Pose backend: bundled OpenPose")
        except Exception as e:
            print(f"[VTON] OpenPose fallback failed ({e}) — skeleton will be blank")
            self._openpose = None
            self._backend = "none"

    def extract(self, image: Image.Image) -> Dict[str, Any]:
        if self._backend == "mediapipe":
            return self._extract_mediapipe(image)
        if self.detector is not None:
            return self._extract_dwpose(image)
        if self._openpose is not None:
            return self._extract_openpose(image)
        return self._blank(image)

    def _extract_mediapipe(self, image: Image.Image) -> Dict[str, Any]:
        import mediapipe as mp

        rgb = np.array(image.convert("RGB"))
        h, w = rgb.shape[:2]
        with mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
        ) as pose:
            result = pose.process(rgb)

        if not result.pose_landmarks:
            return self._blank(image)

        pts = np.zeros((18, 2), dtype=np.float32)
        vis = np.zeros(18, dtype=np.float32)
        for mp_idx, op_idx in _MP_TO_OP.items():
            lm = result.pose_landmarks.landmark[mp_idx]
            if lm.visibility < 0.3:
                continue
            pts[op_idx] = [lm.x * w, lm.y * h]
            vis[op_idx] = lm.visibility

        # Neck = midpoint of shoulders
        if vis[2] > 0 and vis[5] > 0:
            pts[1] = (pts[2] + pts[5]) / 2.0
            vis[1] = min(vis[2], vis[5])

        keypoints = {"pose_keypoints_2d": pts.reshape(-1).tolist()}
        skeleton = self._draw_skeleton(pts, vis, (w, h))
        return {"skeleton": skeleton, "keypoints": keypoints, "has_pose": True}

    @staticmethod
    def _draw_skeleton(pts: np.ndarray, vis: np.ndarray, size: tuple) -> Image.Image:
        w, h = size
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        for a, b in _OP_BONES:
            if vis[a] < 0.3 or vis[b] < 0.3:
                continue
            pa = tuple(np.round(pts[a]).astype(int))
            pb = tuple(np.round(pts[b]).astype(int))
            cv2.line(canvas, pa, pb, (0, 255, 0), 2, cv2.LINE_AA)
        for i in range(18):
            if vis[i] < 0.3:
                continue
            p = tuple(np.round(pts[i]).astype(int))
            cv2.circle(canvas, p, 3, (255, 0, 0), -1, cv2.LINE_AA)
        return Image.fromarray(canvas)

    def _extract_dwpose(self, image: Image.Image) -> Dict[str, Any]:
        try:
            skeleton = self.detector(image)
            if not isinstance(skeleton, Image.Image):
                skeleton = Image.fromarray(np.array(skeleton).astype(np.uint8))
            # Prefer MediaPipe keypoints for mask geometry even if DWPose draws
            mp_out = self._extract_mediapipe(image)
            return {
                "skeleton": skeleton.convert("RGB").resize(image.size, Image.LANCZOS),
                "keypoints": mp_out.get("keypoints"),
                "has_pose": True,
            }
        except Exception as e:
            print(f"[VTON] DWPose extract error: {e}")
            return self._blank(image)

    def _extract_openpose(self, image: Image.Image) -> Dict[str, Any]:
        try:
            small = image.resize((384, 512), Image.LANCZOS)
            keypoints = self._openpose(small)
            skeleton = Image.new("RGB", image.size, (0, 0, 0))
            return {"skeleton": skeleton, "keypoints": keypoints, "has_pose": True}
        except Exception as e:
            print(f"[VTON] OpenPose extract error: {e}")
            return self._blank(image)

    @staticmethod
    def _blank(image: Image.Image) -> Dict[str, Any]:
        blank = Image.new("RGB", image.size, (0, 0, 0))
        return {"skeleton": blank, "keypoints": None, "has_pose": False}

    def cleanup(self):
        self.detector = None
        self._openpose = None
