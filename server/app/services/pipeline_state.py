"""Shared VTON pipeline singleton state (avoids circular imports)."""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from app.core.pipeline import VTONPipeline

_pipeline: Optional["VTONPipeline"] = None
_pipeline_ready: bool = False
_pipeline_error: Optional[str] = None


def set_pipeline(pipeline: "VTONPipeline") -> None:
    global _pipeline, _pipeline_ready, _pipeline_error
    _pipeline = pipeline
    _pipeline_ready = True
    _pipeline_error = None


def set_pipeline_error(error: str) -> None:
    global _pipeline_ready, _pipeline_error
    _pipeline_ready = False
    _pipeline_error = error


def get_pipeline() -> "VTONPipeline":
    if _pipeline is None:
        raise RuntimeError("VTON pipeline is not loaded yet")
    return _pipeline


def is_pipeline_ready() -> bool:
    return _pipeline_ready and _pipeline is not None


def pipeline_error() -> Optional[str]:
    return _pipeline_error
