"""VTON prep configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence


# FASHN class ids: https://huggingface.co/fashn-ai/fashn-human-parser
CATEGORY_LABELS: Dict[str, tuple[str, ...]] = {
    "tops": ("top", "dress", "scarf"),
    "bottoms": ("skirt", "pants", "belt"),
    "one-pieces": ("top", "dress", "scarf", "skirt", "pants", "belt"),
}

PRESERVE_LABELS: tuple[str, ...] = (
    "face",
    "hair",
    "jewelry",
    "bag",
    "glasses",
    "hat",
)

LABEL_TO_ID: Dict[str, int] = {
    "background": 0,
    "face": 1,
    "hair": 2,
    "top": 3,
    "dress": 4,
    "skirt": 5,
    "pants": 6,
    "belt": 7,
    "bag": 8,
    "hat": 9,
    "scarf": 10,
    "glasses": 11,
    "arms": 12,
    "hands": 13,
    "legs": 14,
    "feet": 15,
    "torso": 16,
    "jewelry": 17,
}


@dataclass
class VtonPrepConfig:
    """Config for the try-on mask prep pipeline."""

    category: str = "tops"  # tops | bottoms | one-pieces
    device: str | None = None

    # Stage 0 — person-first extraction
    enable_person_extract: bool = True
    use_birefnet: bool = True
    birefnet_model: str = "ZhengPeng7/BiRefNet"
    # Save Stage-7 composite demo (person prep blended back onto original)
    enable_composite_demo: bool = True

    # Stage 1 — input prep
    enable_upscale: bool = True
    min_long_side: int = 768
    enable_denoise: bool = True
    enable_clahe: bool = True
    enable_sharpen: bool = True
    clahe_clip: float = 2.0
    sharpen_amount: float = 0.35

    # Stage 2 — occluders (off by default when Florence+SAM2 stay warm on 6GB)
    enable_occluders: bool = False
    enable_occluder_sam: bool = False  # box masks only; avoids 2nd SAM on 6GB
    occluder_prompts: tuple[str, ...] = (
        "phone",
        "mobile phone",
        "handbag",
        "backpack",
        "umbrella",
        "bottle",
        "cup",
        "watch",
    )
    grounding_dino_model: str = "IDEA-Research/grounding-dino-tiny"
    occluder_box_threshold: float = 0.30
    occluder_text_threshold: float = 0.25

    # Stage 3 — garment mask
    parser_model: str = "fashn-ai/fashn-human-parser"
    cut_preserve_labels: bool = True
    cut_occluders: bool = True

    # Stage 4 — Florence + SAM co-editor
    enable_florence: bool = True
    enable_sam2: bool = True
    enable_grabcut: bool = True
    enable_guided_filter: bool = True
    # 6GB budget: Florence-base + SAM2-base-plus fit together in fp16
    florence_model: str = "microsoft/Florence-2-base"
    sam2_model: str = "facebook/sam2.1-hiera-base-plus"
    sam2_min_score: float = 0.70
    # Keep editors warm on GPU across images (fast). Set False to unload after each run.
    keep_models_loaded: bool = True
    preload_editors: bool = True
    # Keep BiRefNet loaded across runs only if you have VRAM headroom
    keep_person_extractor: bool = False
    # Florence is the main latency cost — keep calls tiny
    florence_max_prompts: int = 2
    florence_num_beams: int = 1
    florence_max_new_tokens: int = 256
    # Bias toward adding missed garment pixels (matches old OpenCV intent)
    add_only: bool = True
    leakage_threshold: float = 0.28
    max_refinement_iters: int = 2
    min_improvement: float = 0.01
    weight_edge: float = 0.40
    weight_pose: float = 0.15
    weight_appearance: float = 0.45
    weight_vlm: float = 0.0

    save_debug: bool = True

    def garment_label_ids(self) -> List[int]:
        labels = CATEGORY_LABELS.get(self.category, CATEGORY_LABELS["tops"])
        return [LABEL_TO_ID[n] for n in labels if n in LABEL_TO_ID]

    def preserve_label_ids(self) -> List[int]:
        return [LABEL_TO_ID[n] for n in PRESERVE_LABELS if n in LABEL_TO_ID]
