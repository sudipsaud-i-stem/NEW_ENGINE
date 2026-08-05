"""VTON preprocessing pipeline (person-first).

0. Person extract — BiRefNet / SAM2 / GrabCut
1. Input prep — CLAHE / denoise / sharpen on isolated person
2. Occluders — Grounding DINO + SAM (person-constrained)
3. SegFormer garment mask — FASHN by category; cut preserve/occluders
4. Florence-2 + SAM 2 co-editor + agnostic neck bridge
7. Composite-back — soft alpha blend onto original background
"""

from .pipeline import VtonPrepPipeline, VtonPrepResult
from .config import VtonPrepConfig
from .person_extractor import PersonExtractor, PersonExtraction, composite_back
from .stage4_vton_editor import Stage4VTONEditor, Stage4Result

__all__ = [
    "VtonPrepPipeline",
    "VtonPrepResult",
    "VtonPrepConfig",
    "PersonExtractor",
    "PersonExtraction",
    "composite_back",
    "Stage4VTONEditor",
    "Stage4Result",
]
