"""Stage 4 co-editor: leakage → Florence analyzer → SAM2 executor → agnostic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from human_mask_pipeline.config import PipelineConfig
from human_mask_pipeline.leakage.fusion import LeakageResult, fuse_leakage
from human_mask_pipeline.pose.pose_estimator import PoseEstimator, PoseResult
from human_mask_pipeline.refinement.refiner import MaskRefiner

from .agnostic_generator import AgnosticMaskGenerator, neck_continuity_score
from .config import VtonPrepConfig
from .florence_editor import FlorenceVTONEditor
from .sam2_executor import SAM2VTONExecutor


@dataclass
class Stage4Result:
    refined_garment_mask: np.ndarray
    agnostic_mask: np.ndarray
    initial_leakage: LeakageResult
    final_leakage: LeakageResult
    pose: PoseResult
    florence_tasks: List[dict] = field(default_factory=list)
    hole_regions: Optional[np.ndarray] = None
    neck_metrics: Dict[str, float] = field(default_factory=dict)
    iterations: int = 1
    improved: bool = False
    editor_backend: str = "grabcut"


class Stage4VTONEditor:
    """
    Replaces OpenCV add-only fix with:

      leakage detectors → Florence-2 targets → SAM 2 adds → GrabCut tiny cleanup
      → agnostic mask (neck bridge)

    On 6GB GPUs: keep Florence-base + SAM2-base-plus warm in VRAM for fast repeats.
    """

    def __init__(self, config: VtonPrepConfig):
        self.config = config
        if config.device is None:
            try:
                import torch

                config.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                config.device = "cpu"
        self.pipe_cfg = PipelineConfig(
            device=config.device,
            enable_sam2=False,  # SAM handled by SAM2VTONExecutor, not MaskRefiner
            enable_grabcut=config.enable_grabcut,
            enable_guided_filter=config.enable_guided_filter,
            enable_vlm=False,
            leakage_threshold=config.leakage_threshold,
            max_refinement_iters=config.max_refinement_iters,
            min_improvement=config.min_improvement,
            weight_edge=config.weight_edge,
            weight_pose=config.weight_pose,
            weight_appearance=config.weight_appearance,
            weight_vlm=0.0,
            save_debug=config.save_debug,
        )
        print(f"[stage4] device={config.device}")
        print("[stage4] Loading pose estimator...")
        self.pose_estimator = PoseEstimator(self.pipe_cfg)
        self.local_refiner = MaskRefiner(self.pipe_cfg)
        self.agnostic_gen = AgnosticMaskGenerator()

        self.florence: Optional[FlorenceVTONEditor] = None
        self.sam2: Optional[SAM2VTONExecutor] = None
        if config.enable_florence:
            self.florence = FlorenceVTONEditor(
                model_id=config.florence_model,
                device=config.device,
                max_prompts=config.florence_max_prompts,
                num_beams=config.florence_num_beams,
                max_new_tokens=config.florence_max_new_tokens,
            )
        if config.enable_sam2:
            self.sam2 = SAM2VTONExecutor(
                model_id=config.sam2_model,
                device=config.device,
                min_score=config.sam2_min_score,
            )

        if config.preload_editors:
            self.preload()

    def preload(self) -> None:
        """Load Florence + SAM2 into VRAM together for warm inference."""
        print("[stage4] Preloading editors into GPU/CPU memory...")
        if self.florence is not None and self.config.enable_florence:
            ok = self.florence.load()
            print(f"[stage4] Florence loaded={ok}")
        if self.sam2 is not None and self.config.enable_sam2:
            ok = self.sam2.load()
            print(f"[stage4] SAM2 loaded={ok} backend={getattr(self.sam2, 'backend', '?')}")
        self._log_vram("after preload")

    @staticmethod
    def _log_vram(tag: str) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                used = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                print(
                    f"[vram] {tag}: allocated={used:.2f}GB reserved={reserved:.2f}GB / {total:.2f}GB"
                )
        except Exception:
            pass

    def run(
        self,
        image_bgr: np.ndarray,
        raw_garment_mask: np.ndarray,
        protect_mask: np.ndarray,
        face_mask: np.ndarray,
        hair_mask: np.ndarray,
        category: Optional[str] = None,
        person_mask: Optional[np.ndarray] = None,
    ) -> Stage4Result:
        category = category or self.config.category
        mask = (raw_garment_mask > 0).astype(np.uint8)
        protect = (protect_mask > 0).astype(np.uint8)
        face = (face_mask > 0).astype(np.uint8)
        hair = (hair_mask > 0).astype(np.uint8)
        person = (
            (person_mask > 0).astype(np.uint8)
            if person_mask is not None
            else np.ones_like(mask)
        )
        if person.shape[:2] != mask.shape[:2]:
            person = cv2.resize(
                person, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST
            )

        # Person-first hard bounds
        mask = mask & person
        protect = protect & person
        mask[protect > 0] = 0

        pose = self.pose_estimator.estimate(image_bgr)
        initial_leakage = fuse_leakage(image_bgr, mask, pose, self.pipe_cfg)
        # Ignore leakage outside person
        initial_leakage.heatmap = initial_leakage.heatmap * person.astype(np.float32)
        initial_leakage.error_regions = (
            (initial_leakage.error_regions > 0) & (person > 0)
        ).astype(np.uint8)

        boundary = cv2.dilate(mask, np.ones((15, 15), np.uint8)) - mask
        holes = (
            (initial_leakage.error_regions > 0)
            & (mask == 0)
            & (boundary > 0)
            & (protect == 0)
            & (person > 0)
        ).astype(np.uint8)

        florence_tasks: List[dict] = []
        refined = mask.copy()
        backend = "grabcut"
        keep = self.config.keep_models_loaded

        if self.florence is not None and self.config.enable_florence:
            try:
                florence_tasks = self.florence.analyze_defects(
                    image_bgr,
                    mask,
                    initial_leakage.heatmap,
                    category,
                )
                for t in florence_tasks:
                    tm = t.get("target_mask")
                    if tm is not None:
                        t["target_mask"] = (
                            (tm > 0) & (protect == 0) & (person > 0)
                        ).astype(np.uint8)
                backend = "florence"
            finally:
                if not keep:
                    self.florence.unload()

        if not florence_tasks and category in ("tops", "one-pieces"):
            geo = self._geometric_neckline_target(mask, face, pose)
            if geo is not None and np.any(geo):
                geo = ((geo > 0) & (person > 0) & (protect == 0)).astype(np.uint8)
                if np.any(geo):
                    florence_tasks.append(
                        {
                            "type": "neckline",
                            "prompt": "geometric_neck_gap",
                            "target_mask": geo,
                        }
                    )

        if self.sam2 is not None and self.config.enable_sam2 and florence_tasks:
            try:
                refined = self.sam2.execute_additions(
                    image_bgr, refined, florence_tasks, protect
                )
                refined = self.sam2.smooth_boundary(
                    image_bgr, refined, protect, add_only=self.config.add_only
                )
                backend = "florence+sam2" if backend == "florence" else "sam2"
            finally:
                if not keep:
                    self.sam2.unload()
        elif florence_tasks:
            executor = SAM2VTONExecutor(device=self.config.device)
            refined = executor._grabcut_targets(
                image_bgr, refined, florence_tasks, protect
            )
            backend = f"{backend}+grabcut" if backend != "grabcut" else "grabcut"

        if self.config.enable_grabcut:
            remain = (
                (holes > 0) & (refined == 0) & (protect == 0) & (person > 0)
            ).astype(np.uint8)
            if np.any(remain):
                proposed = self.local_refiner.refine(
                    image_bgr, refined, remain, pose=pose, use_box_prompts=True
                )
                if self.config.add_only:
                    refined = np.maximum(refined, (proposed > 0).astype(np.uint8))
                else:
                    refined = (proposed > 0).astype(np.uint8)

        refined = (refined > 0).astype(np.uint8) & person
        refined[protect > 0] = 0
        if self.config.add_only:
            refined = np.maximum(refined, mask)

        if self.config.enable_guided_filter:
            try:
                soft = cv2.ximgproc.guidedFilter(
                    image_bgr, refined.astype(np.float32), radius=6, eps=0.02
                )
                soft_m = (soft > 0.5).astype(np.uint8)
                refined = np.maximum(refined, soft_m) if self.config.add_only else soft_m
            except Exception:
                pass
        refined = (refined > 0).astype(np.uint8) & person
        refined[protect > 0] = 0

        agnostic = self.agnostic_gen.generate(
            refined,
            pose.keypoints,
            face_mask=face,
            hair_mask=hair,
            category=category,
            confidences=pose.confidences,
            person_mask=person,
        )

        final_leakage = fuse_leakage(image_bgr, refined, pose, self.pipe_cfg)
        final_leakage.heatmap = final_leakage.heatmap * person.astype(np.float32)
        neck = neck_continuity_score(face, refined, agnostic)
        improved = final_leakage.score + self.config.min_improvement < initial_leakage.score

        return Stage4Result(
            refined_garment_mask=refined.astype(np.uint8),
            agnostic_mask=agnostic.astype(np.uint8),
            initial_leakage=initial_leakage,
            final_leakage=final_leakage,
            pose=pose,
            florence_tasks=florence_tasks,
            hole_regions=holes,
            neck_metrics=neck,
            iterations=1,
            improved=improved,
            editor_backend=backend,
        )

    @staticmethod
    def _geometric_neckline_target(
        garment: np.ndarray,
        face: np.ndarray,
        pose: PoseResult,
    ) -> Optional[np.ndarray]:
        """Fallback when Florence is off: band between face bottom and garment top."""
        h, w = garment.shape
        face_ys, face_xs = np.where(face > 0)
        g_ys, g_xs = np.where(garment > 0)
        if len(face_ys) == 0 or len(g_ys) == 0:
            return None

        face_bottom = int(face_ys.max())
        g_top = int(g_ys.min())
        if g_top <= face_bottom + 2:
            # Already touching — still allow a thin fill if there's a lateral gap
            gap_h = 12
        else:
            gap_h = g_top - face_bottom

        if gap_h < 4:
            return None

        x0 = int(min(face_xs.min(), g_xs.min()))
        x1 = int(max(face_xs.max(), g_xs.max()))
        if "left_shoulder" in pose.keypoints and "right_shoulder" in pose.keypoints:
            x0 = int(min(x0, pose.keypoints["left_shoulder"][0], pose.keypoints["right_shoulder"][0]))
            x1 = int(max(x1, pose.keypoints["left_shoulder"][0], pose.keypoints["right_shoulder"][0]))

        y0 = face_bottom
        y1 = min(h, g_top + 8)
        target = np.zeros((h, w), dtype=np.uint8)
        target[y0:y1, max(0, x0) : min(w, x1)] = 1
        target[garment > 0] = 0
        target[face > 0] = 0
        # Keep only near garment
        near = cv2.dilate(garment, np.ones((31, 31), np.uint8))
        target = ((target > 0) & (near > 0)).astype(np.uint8)
        return target if np.any(target) else None
