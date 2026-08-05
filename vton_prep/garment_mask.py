"""Stage 3: SegFormer / FASHN garment mask with preserve + occluder cutouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np

from human_mask_pipeline.config import PipelineConfig
from human_mask_pipeline.parsing.human_parser import FASHN_LABELS, HumanParser, ParseResult

from .config import VtonPrepConfig


@dataclass
class GarmentMaskResult:
    semantic_map: np.ndarray
    garment_mask: np.ndarray  # raw category mask before cutouts
    preserve_mask: np.ndarray
    raw_edit_mask: np.ndarray  # after cutting preserve + occluders
    class_masks: Dict[str, np.ndarray]
    parse: ParseResult


class GarmentMaskBuilder:
    """Build category garment masks using FASHN Human Parser."""

    def __init__(self, config: VtonPrepConfig):
        self.config = config
        parser_cfg = PipelineConfig(
            parser_model=config.parser_model,
            device=config.device,
            exclude_bag_from_mask=False,
        )
        self.parser = HumanParser(parser_cfg)

    def build(
        self,
        image_bgr: np.ndarray,
        occluder_mask: Optional[np.ndarray] = None,
        person_mask: Optional[np.ndarray] = None,
    ) -> GarmentMaskResult:
        parse = self.parser.parse(image_bgr)
        semantic = parse.semantic_map.copy()

        # Hard constraint: nothing outside person can be labeled as body/garment
        if person_mask is not None:
            pm = (person_mask > 0).astype(np.uint8)
            if pm.shape[:2] != semantic.shape[:2]:
                pm = cv2.resize(
                    pm, (semantic.shape[1], semantic.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            semantic[pm == 0] = 0

        garment_ids = self.config.garment_label_ids()
        garment = np.isin(semantic, garment_ids).astype(np.uint8)

        preserve_ids = self.config.preserve_label_ids()
        preserve = np.isin(semantic, preserve_ids).astype(np.uint8)

        edit = garment.copy()
        if self.config.cut_preserve_labels:
            edit[preserve > 0] = 0
        if self.config.cut_occluders and occluder_mask is not None:
            occ = (occluder_mask > 0).astype(np.uint8)
            if occ.shape[:2] != edit.shape[:2]:
                occ = cv2.resize(
                    occ, (edit.shape[1], edit.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            edit[occ > 0] = 0
            preserve = np.maximum(preserve, occ)

        if person_mask is not None:
            pm = (person_mask > 0).astype(np.uint8)
            if pm.shape[:2] != edit.shape[:2]:
                pm = cv2.resize(
                    pm, (edit.shape[1], edit.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            garment = garment & pm
            edit = edit & pm
            preserve = preserve & pm

        # Rebuild class masks from constrained semantic
        class_masks = {
            name: (semantic == cid).astype(np.uint8)
            for cid, name in FASHN_LABELS.items()
            if cid != 0 and np.any(semantic == cid)
        }

        return GarmentMaskResult(
            semantic_map=semantic,
            garment_mask=garment,
            preserve_mask=preserve,
            raw_edit_mask=edit,
            class_masks=class_masks,
            parse=parse,
        )


def colorize_semantic(semantic: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    palette = rng.integers(0, 255, size=(18, 3), dtype=np.uint8)
    palette[0] = (0, 0, 0)
    h, w = semantic.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cid in range(min(18, int(semantic.max()) + 1)):
        color[semantic == cid] = palette[cid]
    return color
