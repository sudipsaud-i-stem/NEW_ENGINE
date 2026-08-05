"""Agnostic VTON mask with neck bridge (fixes discontinuous collar/neck)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class AgnosticMaskGenerator:
    """
    Standard VTON agnostic silhouette from refined garment + pose.

    Key fix: smooth neck bridge between face bottom and shoulders so the
    garment mask is not topologically disconnected at the collar.
    """

    def generate(
        self,
        refined_garment_mask: np.ndarray,
        pose_keypoints: Dict[str, Tuple[float, float]],
        face_mask: np.ndarray,
        hair_mask: np.ndarray,
        category: str = "tops",
        confidences: Optional[Dict[str, float]] = None,
        person_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        h, w = refined_garment_mask.shape[:2]
        garment = (refined_garment_mask > 0).astype(np.uint8)
        face = (face_mask > 0).astype(np.uint8)
        hair = (hair_mask > 0).astype(np.uint8)

        body = self._build_body_region(pose_keypoints, h, w, category, confidences)
        neck = self._build_neck_bridge(pose_keypoints, face, h, w, confidences)

        agnostic = np.maximum(body, neck)
        agnostic = np.maximum(agnostic, garment)
        agnostic[face > 0] = 0
        agnostic[hair > 0] = 0

        agnostic = self._fill_body_holes(agnostic)
        agnostic = self._smooth_silhouette(agnostic)
        agnostic[face > 0] = 0
        agnostic[hair > 0] = 0

        # Hard outer bound: never leave the extracted person
        if person_mask is not None:
            pm = (person_mask > 0).astype(np.uint8)
            if pm.shape[:2] != agnostic.shape[:2]:
                pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_NEAREST)
            agnostic = agnostic & pm

        return agnostic.astype(np.uint8)

    def _build_body_region(
        self,
        kpts: Dict[str, Tuple[float, float]],
        h: int,
        w: int,
        category: str,
        confidences: Optional[Dict[str, float]],
    ) -> np.ndarray:
        names = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
        if category in ("tops", "one-pieces"):
            names += ["left_elbow", "left_wrist", "right_elbow", "right_wrist"]
        if category in ("bottoms", "one-pieces"):
            names += ["left_knee", "left_ankle", "right_knee", "right_ankle"]

        pts = []
        for n in names:
            if n not in kpts:
                continue
            if confidences is not None and confidences.get(n, 0) < 0.25:
                continue
            x, y = kpts[n]
            pts.append([float(x), float(y)])

        mask = np.zeros((h, w), dtype=np.uint8)
        if len(pts) < 3:
            return mask

        arr = np.asarray(pts, dtype=np.float32)
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(arr)
            hull_pts = arr[hull.vertices].reshape(-1, 1, 2).astype(np.int32)
        except Exception:
            hull_pts = arr.reshape(-1, 1, 2).astype(np.int32)

        cv2.fillPoly(mask, [hull_pts], 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (40, 40))
        mask = cv2.dilate(mask, kernel, iterations=2)
        return mask

    def _build_neck_bridge(
        self,
        kpts: Dict[str, Tuple[float, float]],
        face_mask: np.ndarray,
        h: int,
        w: int,
        confidences: Optional[Dict[str, float]],
    ) -> np.ndarray:
        need = ("left_shoulder", "right_shoulder")
        if any(n not in kpts for n in need):
            return np.zeros((h, w), dtype=np.uint8)
        if confidences is not None:
            if any(confidences.get(n, 0) < 0.2 for n in need):
                return np.zeros((h, w), dtype=np.uint8)

        ls = kpts["left_shoulder"]
        rs = kpts["right_shoulder"]

        face_ys, _ = np.where(face_mask > 0)
        if len(face_ys):
            face_bottom = int(face_ys.max())
        elif "nose" in kpts:
            face_bottom = int(kpts["nose"][1] + 20)
        else:
            face_bottom = int(min(ls[1], rs[1]) - 40)

        chin_y = min(h - 1, face_bottom + 10)
        shoulder_y = int(min(ls[1], rs[1]))
        left_x, right_x = int(min(ls[0], rs[0])), int(max(ls[0], rs[0]))
        mid_x = (left_x + right_x) // 2

        curve = []
        steps = 24
        for i in range(steps + 1):
            t = i / steps
            # Quadratic Bezier: L-shoulder → chin mid → R-shoulder
            x = int((1 - t) ** 2 * ls[0] + 2 * (1 - t) * t * mid_x + t**2 * rs[0])
            y = int((1 - t) ** 2 * shoulder_y + 2 * (1 - t) * t * chin_y + t**2 * shoulder_y)
            curve.append([x, y])

        neck = np.zeros((h, w), dtype=np.uint8)
        pts = np.asarray(curve, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(neck, [pts], False, 1, thickness=28)

        # Fill trapezius / neck band rectangle under chin
        y0 = max(0, chin_y - 20)
        y1 = min(h, max(shoulder_y, chin_y) + 35)
        cv2.rectangle(neck, (left_x, y0), (right_x, y1), 1, -1)

        # Soften
        neck = cv2.GaussianBlur(neck.astype(np.float32), (15, 15), 0)
        return (neck > 0.25).astype(np.uint8)

    @staticmethod
    def _fill_body_holes(mask: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
        return filled

    @staticmethod
    def _smooth_silhouette(mask: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(mask.astype(np.float32), (21, 21), 0)
        return (blurred > 0.3).astype(np.uint8)


def neck_continuity_score(
    face_mask: np.ndarray,
    garment_mask: np.ndarray,
    agnostic_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Measure whether face bottom and garment/agnostic are smoothly connected.

    Returns scores in [0, 1]; higher is better.
    """
    face = (face_mask > 0).astype(np.uint8)
    garment = (garment_mask > 0).astype(np.uint8)
    h, w = face.shape

    face_ys, face_xs = np.where(face > 0)
    if len(face_ys) == 0 or not np.any(garment):
        return {
            "neck_continuity": 0.0,
            "neck_gap_ratio": 1.0,
            "neck_bridge_coverage": 0.0,
        }

    face_bottom = int(face_ys.max())
    # Horizontal span under face
    x0, x1 = int(face_xs.min()), int(face_xs.max())
    pad = max(8, (x1 - x0) // 4)
    x0, x1 = max(0, x0 - pad), min(w, x1 + pad)

    y0 = face_bottom
    y1 = min(h, face_bottom + max(40, h // 12))
    band = np.zeros((h, w), dtype=np.uint8)
    band[y0:y1, x0:x1] = 1

    # Gap = band pixels that are neither face nor garment
    gap = ((band > 0) & (face == 0) & (garment == 0)).astype(np.uint8)
    band_area = max(1, int(band.sum()))
    gap_ratio = float(gap.sum()) / band_area

    # Distance between face bottom and nearest garment pixel in the band columns
    g_band = garment[:, x0:x1]
    g_ys = np.where(g_band > 0)[0]
    if len(g_ys):
        gap_px = max(0, int(g_ys.min()) - face_bottom)
        gap_norm = min(1.0, gap_px / 80.0)
    else:
        gap_norm = 1.0

    continuity = float(np.clip(1.0 - 0.6 * gap_ratio - 0.4 * gap_norm, 0.0, 1.0))

    bridge_cov = 0.0
    if agnostic_mask is not None:
        agn = (agnostic_mask > 0).astype(np.uint8)
        bridge = ((band > 0) & (face == 0)).astype(np.uint8)
        if bridge.sum() > 0:
            bridge_cov = float((agn & bridge).sum()) / float(bridge.sum())
        continuity = float(np.clip(0.5 * continuity + 0.5 * bridge_cov, 0.0, 1.0))

    return {
        "neck_continuity": continuity,
        "neck_gap_ratio": gap_ratio,
        "neck_bridge_coverage": bridge_cov,
    }
