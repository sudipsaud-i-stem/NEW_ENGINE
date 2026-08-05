"""End-to-end person-first VTON mask prep pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from human_mask_pipeline.utils.io import ensure_dir, load_image_bgr, save_mask
from human_mask_pipeline.utils.visualize import overlay_heatmap, overlay_mask, draw_pose

from .config import LABEL_TO_ID, VtonPrepConfig
from .garment_mask import GarmentMaskBuilder, colorize_semantic
from .input_prep import prepare_person_image
from .occluders import OccluderDetector
from .person_extractor import PersonExtraction, PersonExtractor, composite_back
from .stage4_vton_editor import Stage4Result, Stage4VTONEditor


@dataclass
class VtonPrepResult:
    original_bgr: np.ndarray
    prepared_bgr: np.ndarray
    person_mask: np.ndarray
    alpha_matte: np.ndarray
    person_bgr: np.ndarray
    person_backend: str
    occluder_mask: np.ndarray
    occluder_detections: List[dict]
    semantic_map: np.ndarray
    garment_mask_raw: np.ndarray
    preserve_mask: np.ndarray
    edit_mask_raw: np.ndarray
    edit_mask_refined: np.ndarray
    agnostic_mask: np.ndarray
    stage4: Stage4Result
    class_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    category: str = "tops"
    debug_dir: Optional[Path] = None
    composite_demo: Optional[np.ndarray] = None

    @property
    def refine(self) -> Stage4Result:
        return self.stage4


def _resize_mask(mask: np.ndarray, size_hw: tuple[int, int], nearest: bool = True) -> np.ndarray:
    h, w = size_hw
    if mask.shape[:2] == (h, w):
        return mask
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(mask, (w, h), interpolation=interp)


class VtonPrepPipeline:
    """
    Person-first try-on prep:

      0) extract person (BiRefNet → SAM2 → GrabCut)
      1) input prep on isolated person
      2) occluders (constrained to person)
      3) SegFormer / FASHN garment mask (constrained to person)
      4) Florence-2 + SAM 2 co-editor + agnostic (person-bounded)
      7) optional composite-back demo
    """

    def __init__(self, config: Optional[VtonPrepConfig] = None):
        self.config = config or VtonPrepConfig()
        print("[vton] Stage models loading...")
        # Delay Florence/SAM2 preload until Stage 0 frees VRAM
        preload = self.config.preload_editors
        self.config.preload_editors = False
        self.occluders = OccluderDetector(self.config)
        self.garment_builder = GarmentMaskBuilder(self.config)
        self.stage4 = Stage4VTONEditor(self.config)
        self.config.preload_editors = preload
        self._editors_ready = False
        self.extractor = (
            PersonExtractor(
                device=self.config.device,
                use_birefnet=self.config.use_birefnet,
                birefnet_model=self.config.birefnet_model,
            )
            if self.config.enable_person_extract
            else None
        )

    def _ensure_editors(self) -> None:
        if self._editors_ready:
            return
        if self.config.preload_editors:
            self.stage4.preload()
        self._editors_ready = True

    def run(
        self,
        image: str | Path | np.ndarray,
        output_dir: str | Path | None = None,
        category: Optional[str] = None,
    ) -> VtonPrepResult:
        if category:
            self.config.category = category

        if isinstance(image, (str, Path)):
            original = load_image_bgr(image)
            stem = Path(image).stem
        else:
            original = image
            stem = "result"

        out_dir = None
        if output_dir is not None:
            out_dir = ensure_dir(Path(output_dir) / stem)

        # === STAGE 0: PERSON EXTRACTION ===
        if self.extractor is not None and self.config.enable_person_extract:
            print("[0] Extracting person...")
            extraction = self.extractor.extract(original)
            # Always free BiRefNet before DINO/Florence on 6GB cards
            if not self.config.keep_person_extractor:
                self.extractor.unload()
            person_bgr = extraction.person_bgr
            person_mask0 = extraction.person_mask
            alpha0 = extraction.alpha_matte
            person_backend = extraction.backend
        else:
            extraction = None
            person_bgr = original
            person_mask0 = np.ones(original.shape[:2], dtype=np.uint8)
            alpha0 = np.ones(original.shape[:2], dtype=np.float32)
            person_backend = "disabled"

        # === STAGE 1: PREP (isolated) ===
        print("[1] Prepping isolated person...")
        prepared = prepare_person_image(person_bgr, self.config, person_mask=person_mask0)
        ph, pw = prepared.shape[:2]
        person_mask = (_resize_mask(person_mask0, (ph, pw)) > 0).astype(np.uint8)
        alpha = _resize_mask(alpha0, (ph, pw), nearest=False).astype(np.float32)
        if alpha.max() > 1.0:
            alpha = alpha / 255.0
        prepared = prepared.copy()
        prepared[person_mask == 0] = 255

        # === STAGE 2: OCCLUDERS (then unload DINO before Florence) ===
        print("[2] Detecting occluders...")
        occluder_mask, detections = self.occluders.detect(prepared, person_mask=person_mask)
        self.occluders.unload()

        # Florence/SAM load only after Stage 0+2 freed VRAM
        self._ensure_editors()

        # === STAGE 3: PARSING ===
        print("[3] Parsing garment...")
        garment = self.garment_builder.build(
            prepared, occluder_mask=occluder_mask, person_mask=person_mask
        )

        face = (garment.semantic_map == LABEL_TO_ID["face"]).astype(np.uint8)
        hair = (garment.semantic_map == LABEL_TO_ID["hair"]).astype(np.uint8)

        # === STAGE 4: LEAKAGE + FLORENCE/SAM2 + AGNOSTIC ===
        print("[4] Florence/SAM2 edit + agnostic...")
        stage4 = self.stage4.run(
            prepared,
            garment.raw_edit_mask,
            protect_mask=garment.preserve_mask,
            face_mask=face,
            hair_mask=hair,
            category=self.config.category,
            person_mask=person_mask,
        )

        # === STAGE 7: COMPOSITE DEMO (prep person → original bg) ===
        composite = None
        if self.config.enable_composite_demo:
            # Demo uses prepared person on original background via Stage-0 alpha
            composite = composite_back(prepared, original, alpha0)

        result = VtonPrepResult(
            original_bgr=original,
            prepared_bgr=prepared,
            person_mask=person_mask,
            alpha_matte=alpha,
            person_bgr=person_bgr if extraction is not None else prepared,
            person_backend=person_backend,
            occluder_mask=occluder_mask,
            occluder_detections=detections,
            semantic_map=garment.semantic_map,
            garment_mask_raw=garment.garment_mask,
            preserve_mask=garment.preserve_mask,
            edit_mask_raw=garment.raw_edit_mask,
            edit_mask_refined=stage4.refined_garment_mask,
            agnostic_mask=stage4.agnostic_mask,
            stage4=stage4,
            class_masks=garment.class_masks,
            category=self.config.category,
            debug_dir=out_dir,
            composite_demo=composite,
        )

        if out_dir is not None:
            self._save(result, out_dir, alpha0=alpha0)

        return result

    def _save(
        self,
        result: VtonPrepResult,
        out_dir: Path,
        alpha0: Optional[np.ndarray] = None,
    ) -> None:
        cv2.imwrite(str(out_dir / "input.jpg"), result.original_bgr)

        # Stage 0
        cv2.imwrite(str(out_dir / "00_person_isolated.jpg"), result.person_bgr)
        save_mask(out_dir / "00_person_mask.png", result.person_mask)
        alpha_src = alpha0 if alpha0 is not None else result.alpha_matte
        alpha_u8 = (np.clip(alpha_src.astype(np.float32), 0, 1) * 255).astype(np.uint8)
        # Soft matte — do not binarize via save_mask
        cv2.imwrite(str(out_dir / "00_alpha_matte.png"), alpha_u8)
        cv2.imwrite(
            str(out_dir / "00_alpha_matte_prepared.png"),
            (np.clip(result.alpha_matte.astype(np.float32), 0, 1) * 255).astype(np.uint8),
        )

        cv2.imwrite(str(out_dir / "01_prepared.jpg"), result.prepared_bgr)

        save_mask(out_dir / "02_occluders.png", result.occluder_mask)
        occ_vis = overlay_mask(
            result.prepared_bgr, result.occluder_mask, color=(40, 40, 220), alpha=0.45
        )
        for d in result.occluder_detections:
            x1, y1, x2, y2 = d["box"]
            cv2.rectangle(occ_vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(
                occ_vis,
                f"{d['label']}:{d['score']:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(out_dir / "02_occluders_overlay.jpg"), occ_vis)

        cv2.imwrite(str(out_dir / "03_semantic_map.png"), colorize_semantic(result.semantic_map))
        save_mask(out_dir / "03_garment_raw.png", result.garment_mask_raw)
        save_mask(out_dir / "03_preserve.png", result.preserve_mask)
        save_mask(out_dir / "03_edit_mask_raw.png", result.edit_mask_raw)
        cv2.imwrite(
            str(out_dir / "03_edit_mask_raw_overlay.jpg"),
            overlay_mask(result.prepared_bgr, result.edit_mask_raw, color=(0, 200, 255)),
        )

        s4 = result.stage4
        heat = s4.initial_leakage.heatmap
        save_mask(
            out_dir / "04_hole_regions.png",
            s4.hole_regions if s4.hole_regions is not None else np.zeros_like(result.edit_mask_raw),
        )
        cv2.imwrite(str(out_dir / "04_leakage_heatmap.jpg"), overlay_heatmap(result.prepared_bgr, heat))
        heat_u8 = ((heat / max(float(heat.max()), 1e-6)) * 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / "04_leakage_raw.png"), heat_u8)

        if s4.florence_tasks:
            combo = np.zeros_like(result.edit_mask_raw)
            for i, task in enumerate(s4.florence_tasks):
                tm = task.get("target_mask")
                if tm is None:
                    continue
                save_mask(out_dir / f"04_florence_task_{i}_{task.get('type','x')}.png", tm)
                combo = np.maximum(combo, (tm > 0).astype(np.uint8))
            cv2.imwrite(
                str(out_dir / "04_florence_targets_overlay.jpg"),
                overlay_mask(result.prepared_bgr, combo, color=(255, 120, 40)),
            )

        save_mask(out_dir / "05_edit_mask_refined.png", result.edit_mask_refined)
        cv2.imwrite(
            str(out_dir / "05_edit_mask_refined_overlay.jpg"),
            overlay_mask(result.prepared_bgr, result.edit_mask_refined, color=(80, 160, 255)),
        )

        save_mask(out_dir / "06_agnostic_mask.png", result.agnostic_mask)
        cv2.imwrite(
            str(out_dir / "06_agnostic_overlay.jpg"),
            overlay_mask(result.prepared_bgr, result.agnostic_mask, color=(180, 90, 220), alpha=0.4),
        )

        if result.composite_demo is not None:
            cv2.imwrite(str(out_dir / "07_composite_demo.jpg"), result.composite_demo)

        before = overlay_mask(result.prepared_bgr, result.edit_mask_raw, color=(0, 200, 255))
        after = overlay_mask(result.prepared_bgr, result.edit_mask_refined, color=(80, 160, 255))
        agn = overlay_mask(result.prepared_bgr, result.agnostic_mask, color=(180, 90, 220), alpha=0.4)
        pose_img = draw_pose(
            result.prepared_bgr,
            s4.pose.keypoints,
            confidences=s4.pose.confidences,
        )
        h = min(before.shape[0], after.shape[0], agn.shape[0], pose_img.shape[0])

        def _rz(img):
            return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))

        panel = np.hstack([_rz(result.prepared_bgr), _rz(before), _rz(after), _rz(agn)])
        cv2.imwrite(str(out_dir / "debug_panel.jpg"), panel)
        cv2.imwrite(str(out_dir / "debug_pose.jpg"), pose_img)

        class_dir = ensure_dir(out_dir / "classes")
        for name, m in result.class_masks.items():
            save_mask(class_dir / f"{name}.png", m)

        added = int(np.sum((result.edit_mask_refined > 0) & (result.edit_mask_raw == 0)))
        removed = int(np.sum((result.edit_mask_refined == 0) & (result.edit_mask_raw > 0)))
        nm = s4.neck_metrics
        person_ratio = float(result.person_mask.mean())
        metrics = (
            f"pipeline=vton_prep_person_first\n"
            f"category={result.category}\n"
            f"person_backend={result.person_backend}\n"
            f"person_fg_ratio={person_ratio:.4f}\n"
            f"occluder_backend={self.occluders.backend}\n"
            f"occluder_count={len(result.occluder_detections)}\n"
            f"editor_backend={s4.editor_backend}\n"
            f"florence_tasks={len(s4.florence_tasks)}\n"
            f"add_only={self.config.add_only}\n"
            f"initial_leakage_score={s4.initial_leakage.score:.4f}\n"
            f"final_leakage_score={s4.final_leakage.score:.4f}\n"
            f"iterations={s4.iterations}\n"
            f"improved={s4.improved}\n"
            f"mask_fg_ratio_initial={result.edit_mask_raw.mean():.4f}\n"
            f"mask_fg_ratio_refined={result.edit_mask_refined.mean():.4f}\n"
            f"pixels_added={added}\n"
            f"pixels_removed={removed}\n"
            f"neck_continuity={nm.get('neck_continuity', 0):.4f}\n"
            f"neck_gap_ratio={nm.get('neck_gap_ratio', 0):.4f}\n"
            f"neck_bridge_coverage={nm.get('neck_bridge_coverage', 0):.4f}\n"
        )
        (out_dir / "metrics.txt").write_text(metrics, encoding="utf-8")
        print(metrics)

        save_mask(out_dir / "mask_initial.png", result.edit_mask_raw)
        save_mask(out_dir / "mask_refined.png", result.edit_mask_refined)
        cv2.imwrite(str(out_dir / "initial_overlay.jpg"), before)
        cv2.imwrite(str(out_dir / "refined_overlay.jpg"), after)
        cv2.imwrite(str(out_dir / "semantic_map.png"), colorize_semantic(result.semantic_map))
        cv2.imwrite(str(out_dir / "leakage_heatmap.jpg"), overlay_heatmap(result.prepared_bgr, heat))
        cv2.imwrite(str(out_dir / "leakage_raw.png"), heat_u8)
        save_mask(
            out_dir / "error_regions.png",
            s4.hole_regions if s4.hole_regions is not None else np.zeros_like(result.edit_mask_raw),
        )
