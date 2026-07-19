"""Health check and readiness endpoints."""

from fastapi import APIRouter, Request

from app.services import pipeline_state
from app.utils.gpu_utils import GPUManager

router = APIRouter()


@router.get("/health")
async def health():
    """Basic health check."""
    return {
        "status": "ok",
        "pipeline_ready": pipeline_state.is_pipeline_ready(),
        "pipeline_error": pipeline_state.pipeline_error(),
    }


@router.get("/health/gpu")
async def health_gpu(request: Request):
    """GPU status."""
    gpu = getattr(request.app.state, "gpu_manager", None) or GPUManager()
    return gpu.get_info()


@router.get("/health/ready")
async def health_ready():
    """Kubernetes readiness probe — true when IDM-VTON pipeline is loaded."""
    ready = pipeline_state.is_pipeline_ready()
    err = pipeline_state.pipeline_error()
    payload = {
        "ready": ready,
        "reason": None if ready else (err or "Pipeline still loading"),
    }
    if not ready:
        return payload
    return payload


@router.get("/health/live")
async def health_live():
    """Kubernetes liveness probe."""
    return {"alive": True}
