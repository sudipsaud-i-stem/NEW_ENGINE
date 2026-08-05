"""Full Human Mask Editor & Leakage Detector Pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from .config import PipelineConfig
from .leakage.fusion import LeakageResult, fuse_leakage
from .parsing.human_parser import HumanParser, ParseResult
from .pose.pose_estimator import PoseEstimator, PoseResult
from .refinement.refiner import MaskRefiner
from .utils.io import ensure_dir, load_image_bgr, save_mask
from .utils.visualize import save_debug_panel


@dataclass
class PipelineResult:
    image: np.ndarray
    initial_mask: np.ndarray
    refined_mask: np.ndarray
    semantic_map: np.ndarray
    pose: PoseResult
    leakage: LeakageResult
    final_leakage: LeakageResult
    iterations: int = 1
    improved: bool = True
    class_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    debug_dir: Optional[Path] = None


class HumanMaskPipeline:
    """
    End-to-end pipeline:
      parse → pose → leakage detect → refine → validate (loop)
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        print("[pipeline] Loading human parser...")
        self.parser = HumanParser(self.config)
        print("[pipeline] Loading pose estimator...")
        self.pose_estimator = PoseEstimator(self.config)
        print("[pipeline] Loading mask refiner...")
        self.refiner = MaskRefiner(self.config)

    def run(
        self,
        image: str | Path | np.ndarray,
        output_dir: str | Path | None = None,
    ) -> PipelineResult:
        if isinstance(image, (str, Path)):
            image_bgr = load_image_bgr(image)
            stem = Path(image).stem
        else:
            image_bgr = image
            stem = "result"

        out_dir = None
        if output_dir is not None:
            out_dir = ensure_dir(Path(output_dir) / stem)

        # Stage 1: Human parsing
        parse: ParseResult = self.parser.parse(image_bgr)
        initial_mask = parse.binary_mask.copy()

        # Stage 2: Pose
        pose: PoseResult = self.pose_estimator.estimate(image_bgr)

        # Stage 3: Leakage detection
        leakage = fuse_leakage(image_bgr, initial_mask, pose, self.config)

        # Stage 4+5: Refine + validation loop
        current_mask = initial_mask.copy()
        current_leakage = leakage
        best_mask = current_mask
        best_leakage = current_leakage
        improved = False
        use_box = False
        iterations = 0

        for _ in range(max(1, self.config.max_refinement_iters)):
            iterations += 1
            refined = self.refiner.refine(
                image_bgr,
                current_mask,
                current_leakage.error_regions,
                pose=pose,
                use_box_prompts=use_box,
            )
            new_leakage = fuse_leakage(image_bgr, refined, pose, self.config)

            if new_leakage.score + self.config.min_improvement < current_leakage.score:
                current_mask = refined
                current_leakage = new_leakage
                best_mask = refined
                best_leakage = new_leakage
                improved = True
                continue

            # Try alternative prompting strategy once
            if not use_box:
                use_box = True
                alt = self.refiner.refine(
                    image_bgr,
                    current_mask,
                    current_leakage.error_regions,
                    pose=pose,
                    use_box_prompts=True,
                )
                alt_leakage = fuse_leakage(image_bgr, alt, pose, self.config)
                if alt_leakage.score + self.config.min_improvement < current_leakage.score:
                    current_mask = alt
                    current_leakage = alt_leakage
                    best_mask = alt
                    best_leakage = alt_leakage
                    improved = True
                    continue
            break

        result = PipelineResult(
            image=image_bgr,
            initial_mask=initial_mask,
            refined_mask=best_mask,
            semantic_map=parse.semantic_map,
            pose=pose,
            leakage=leakage,
            final_leakage=best_leakage,
            iterations=iterations,
            improved=improved,
            class_masks=parse.class_masks,
            debug_dir=out_dir,
        )

        if out_dir is not None:
            self._save_outputs(result, out_dir)

        return result

    def _save_outputs(self, result: PipelineResult, out_dir: Path) -> None:
        save_mask(out_dir / "mask_initial.png", result.initial_mask)
        save_mask(out_dir / "mask_refined.png", result.refined_mask)
        save_mask(out_dir / "error_regions.png", result.leakage.error_regions)

        heat_u8 = (
            (result.leakage.heatmap / max(result.leakage.heatmap.max(), 1e-6)) * 255
        ).astype(np.uint8)
        cv2.imwrite(str(out_dir / "leakage_raw.png"), heat_u8)

        # Per-class masks
        class_dir = ensure_dir(out_dir / "classes")
        for name, m in result.class_masks.items():
            save_mask(class_dir / f"{name}.png", m)

        # Semantic map visualization
        sem_color = self._colorize_semantic(result.semantic_map)
        cv2.imwrite(str(out_dir / "semantic_map.png"), sem_color)

        if self.config.save_debug:
            save_debug_panel(
                out_dir,
                result.image,
                result.initial_mask,
                result.refined_mask,
                result.leakage.heatmap,
                result.pose.keypoints,
                confidences=result.pose.confidences,
                extra_panels=[
                    ("edge leakage", self._heat(result.image, result.leakage.components["edge"])),
                    ("pose leakage", self._heat(result.image, result.leakage.components["pose"])),
                    (
                        "appearance leakage",
                        self._heat(result.image, result.leakage.components["appearance"]),
                    ),
                ],
            )

        metrics = (
            f"initial_leakage_score={result.leakage.score:.4f}\n"
            f"final_leakage_score={result.final_leakage.score:.4f}\n"
            f"iterations={result.iterations}\n"
            f"improved={result.improved}\n"
            f"mask_fg_ratio_initial={result.initial_mask.mean():.4f}\n"
            f"mask_fg_ratio_refined={result.refined_mask.mean():.4f}\n"
        )
        (out_dir / "metrics.txt").write_text(metrics, encoding="utf-8")
        print(metrics)

    @staticmethod
    def _heat(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        from .utils.visualize import overlay_heatmap

        return overlay_heatmap(image, heatmap)

    @staticmethod
    def _colorize_semantic(semantic: np.ndarray) -> np.ndarray:
        # Deterministic palette for 18 classes
        rng = np.random.default_rng(42)
        palette = rng.integers(0, 255, size=(18, 3), dtype=np.uint8)
        palette[0] = (0, 0, 0)
        h, w = semantic.shape
        color = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in range(18):
            color[semantic == cid] = palette[cid]
        return color
