"""Stage 1: Human parsing via FASHN Human Parser (with HF fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ..config import PipelineConfig

# FASHN 18-class label map
FASHN_LABELS: Dict[int, str] = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}


@dataclass
class ParseResult:
    """Semantic parse output."""

    semantic_map: np.ndarray  # (H, W) class ids
    binary_mask: np.ndarray  # (H, W) uint8 {0,1}
    class_masks: Dict[str, np.ndarray]
    labels: Dict[int, str]


class HumanParser:
    """Production human parser with FASHN package preferred, transformers fallback."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.device = self._resolve_device(self.config.device)
        self._backend = None
        self._parser = None
        self._hf_model = None
        self._hf_processor = None
        self._load()

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        if device:
            return device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self) -> None:
        # Preferred: official package (matches training preprocessing)
        try:
            from fashn_human_parser import FashnHumanParser

            self._parser = FashnHumanParser(device=self.device)
            self._backend = "fashn_package"
            return
        except Exception:
            pass

        # Fallback: transformers SegFormer
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        model_id = self.config.parser_model
        self._hf_processor = SegformerImageProcessor.from_pretrained(model_id)
        self._hf_model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        self._hf_model.to(self.device)
        self._hf_model.eval()
        self._backend = "transformers"

    def parse(self, image_bgr: np.ndarray) -> ParseResult:
        if self._backend == "fashn_package":
            semantic = self._parse_fashn_package(image_bgr)
        else:
            semantic = self._parse_transformers(image_bgr)

        fg_ids = set(self.config.foreground_class_ids)
        if self.config.exclude_bag_from_mask:
            fg_ids.discard(8)

        binary = np.isin(semantic, list(fg_ids)).astype(np.uint8)
        class_masks = {
            name: (semantic == cid).astype(np.uint8)
            for cid, name in FASHN_LABELS.items()
            if cid != 0 and np.any(semantic == cid)
        }
        return ParseResult(
            semantic_map=semantic.astype(np.int32),
            binary_mask=binary,
            class_masks=class_masks,
            labels=FASHN_LABELS,
        )

    def _parse_fashn_package(self, image_bgr: np.ndarray) -> np.ndarray:
        # Official package expects RGB uint8 ndarray
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        semantic = self._parser.predict(rgb)
        semantic = np.asarray(semantic)
        if semantic.shape[:2] != image_bgr.shape[:2]:
            semantic = cv2.resize(
                semantic.astype(np.float32),
                (image_bgr.shape[1], image_bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)
        return semantic.astype(np.int32)

    @torch.inference_mode()
    def _parse_transformers(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        inputs = self._hf_processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self._hf_model(**inputs).logits
        upsampled = torch.nn.functional.interpolate(
            logits,
            size=pil.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        return upsampled.argmax(dim=1).squeeze().cpu().numpy().astype(np.int32)
