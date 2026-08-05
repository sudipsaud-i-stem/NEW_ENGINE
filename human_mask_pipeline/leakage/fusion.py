"""Fuse detector outputs into a single leakage heatmap."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np

from ..config import PipelineConfig
from ..pose.pose_estimator import PoseResult
from .detectors import (
    detect_appearance_leakage,
    detect_edge_leakage,
    detect_pose_leakage,
    detect_vlm_leakage,
)


@dataclass
class LeakageResult:
    heatmap: np.ndarray
    error_regions: np.ndarray  # binary uint8
    components: Dict[str, np.ndarray] = field(default_factory=dict)
    score: float = 0.0


def leakage_score(heatmap: np.ndarray) -> float:
    """Scalar severity in [0, 1]-ish units (mean of top quartile)."""
    flat = heatmap.astype(np.float32).ravel()
    if flat.size == 0:
        return 0.0
    thresh = np.quantile(flat, 0.75)
    top = flat[flat >= thresh]
    return float(top.mean()) if top.size else float(flat.mean())


def fuse_leakage(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    pose: PoseResult,
    config: Optional[PipelineConfig] = None,
) -> LeakageResult:
    cfg = config or PipelineConfig()
    weights = cfg.fusion_weights()

    edge = detect_edge_leakage(image_bgr, mask, cfg)
    pose_l = detect_pose_leakage(mask, pose, cfg)
    appearance = detect_appearance_leakage(image_bgr, mask, cfg)
    vlm = detect_vlm_leakage(image_bgr, mask, pose, cfg)

    heatmap = (
        weights["edge"] * edge
        + weights["pose"] * pose_l
        + weights["appearance"] * appearance
        + weights["vlm"] * vlm
    ).astype(np.float32)

    # Light blur so connectedComponents get coherent blobs
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), 1.2)
    error_regions = (heatmap >= cfg.leakage_threshold).astype(np.uint8)

    return LeakageResult(
        heatmap=heatmap,
        error_regions=error_regions,
        components={
            "edge": edge,
            "pose": pose_l,
            "appearance": appearance,
            "vlm": vlm,
        },
        score=leakage_score(heatmap),
    )
