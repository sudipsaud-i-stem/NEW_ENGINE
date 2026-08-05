"""Pipeline configuration defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class PipelineConfig:
    """Tunable weights and thresholds for the full pipeline."""

    # Model ids / backends
    parser_model: str = "fashn-ai/fashn-human-parser"
    pose_model: str = "yolov8n-pose.pt"
    sam2_model: str = "facebook/sam2.1-hiera-large"
    florence_model: str = "microsoft/Florence-2-base"

    # Feature toggles
    enable_vlm: bool = False
    enable_sam2: bool = True
    enable_grabcut: bool = True
    enable_guided_filter: bool = True
    device: str | None = None  # "cuda", "cpu", or None = auto

    # Leakage fusion weights
    weight_edge: float = 0.35
    weight_pose: float = 0.30
    weight_appearance: float = 0.25
    weight_vlm: float = 0.10

    # Thresholds
    leakage_threshold: float = 0.35
    max_refinement_iters: int = 2
    min_improvement: float = 0.02

    # Detector params
    canny_low: int = 50
    canny_high: int = 150
    gmm_components: int = 5
    pose_keypoint_radius: int = 15
    joint_neighborhood: int = 20

    # Class ids treated as human foreground (FASHN schema, exclude background=0)
    # Optionally exclude bag=8 if you want body-only masks
    foreground_class_ids: tuple[int, ...] = tuple(range(1, 18))
    exclude_bag_from_mask: bool = False

    # Visualization
    save_debug: bool = True

    def fusion_weights(self) -> Dict[str, float]:
        weights = {
            "edge": self.weight_edge,
            "pose": self.weight_pose,
            "appearance": self.weight_appearance,
            "vlm": self.weight_vlm if self.enable_vlm else 0.0,
        }
        total = sum(weights.values()) or 1.0
        return {k: v / total for k, v in weights.items()}
