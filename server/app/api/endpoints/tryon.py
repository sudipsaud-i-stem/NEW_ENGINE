"""Virtual try-on API endpoints."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.core.pipeline import VTONPipeline
from app.services import job_store, pipeline_state

router = APIRouter()


def create_pipeline() -> VTONPipeline:
    """Factory used by app lifespan to preload the pipeline."""
    return VTONPipeline(
        enable_face_restore=settings.ENABLE_FACE_RESTORE,
        enable_quality_check=settings.ENABLE_QUALITY_CHECK,
    )


def _public_path(path: Optional[str]) -> Optional[str]:
    """Convert absolute filesystem paths under OUTPUTS_DIR to /outputs/... URLs."""
    if not path:
        return None
    if path.startswith("http://") or path.startswith("https://") or path.startswith("/outputs/"):
        return path
    try:
        resolved = Path(path).resolve()
        outputs = settings.OUTPUTS_DIR.resolve()
        if outputs in resolved.parents or resolved.parent == outputs:
            rel = resolved.relative_to(outputs)
            return f"/outputs/{rel.as_posix()}"
    except Exception:
        pass
    return path


def _publicize_job(job: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(job)
    out["result_path"] = _public_path(job.get("result_path"))
    out["multiview_paths"] = [_public_path(p) for p in (job.get("multiview_paths") or [])]

    stages: List[Dict[str, Any]] = []
    for stage in job.get("stages") or []:
        s = dict(stage)
        s["output_image"] = _public_path(s.get("output_image"))
        details = dict(s.get("details") or {})
        for key, val in list(details.items()):
            if isinstance(val, str) and (
                val.endswith((".png", ".jpg", ".jpeg", ".webp")) or "/outputs" in val
            ):
                details[key] = _public_path(val)
            elif isinstance(val, dict):
                details[key] = {
                    k: _public_path(v) if isinstance(v, str) else v
                    for k, v in val.items()
                }
        s["details"] = details
        stages.append(s)
    out["stages"] = stages

    # Hybrid analysis metadata (artifact URLs)
    meta = dict(job.get("metadata") or {})
    analysis = dict(meta.get("analysis") or {})
    arts = analysis.get("artifacts")
    if isinstance(arts, dict):
        analysis["artifacts"] = {
            k: _public_path(v) if isinstance(v, str) else v for k, v in arts.items()
        }
        meta["analysis"] = analysis
        out["metadata"] = meta
        out["analysis"] = analysis
    return out


def _save_upload(upload: UploadFile, prefix: str) -> str:
    suffix = Path(upload.filename or "image.png").suffix or ".png"
    name = f"{prefix}_{uuid.uuid4().hex}{suffix}"
    dest = settings.TEMP_DIR / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = upload.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file upload")
    dest.write_bytes(content)
    return str(dest.resolve())


def _run_tryon_job(
    job_id: str,
    person_path: str,
    garment_path: str,
    category: str,
    steps: int,
    guidance_scale: float,
    seed: int,
    enable_upscale: bool,
    enable_face_restore: bool,
    output_format: str,
    garment_description: str,
    use_new_engine: bool = False,
) -> None:
    started = time.time()
    mode = "hybrid NEW_ENGINE→IDM" if use_new_engine else "normal"
    job_store.update_job(job_id, status="running", progress=f"Starting {mode} pipeline")
    try:
        pipeline = pipeline_state.get_pipeline()
        run_fn = pipeline.run_hybrid if use_new_engine else pipeline.run
        result = run_fn(
            person_path=person_path,
            garment_path=garment_path,
            category=category,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            enable_upscale=enable_upscale,
            enable_face_restore=enable_face_restore,
            output_format=output_format,
            job_id=job_id,
            garment_description=garment_description,
        )
        elapsed = time.time() - started
        meta = dict(result.get("quality_details") or {})
        if result.get("analysis"):
            meta["analysis"] = result["analysis"]
        meta["pipeline_mode"] = "hybrid" if use_new_engine else "normal"
        if result.get("success"):
            job_store.update_job(
                job_id,
                status="completed",
                progress="Done",
                result_path=result.get("result_path"),
                multiview_paths=result.get("multiview_paths") or [],
                quality_score=result.get("quality_score"),
                stages=result.get("stages") or [],
                processing_time=elapsed,
                error=None,
                metadata=meta,
            )
        else:
            job_store.update_job(
                job_id,
                status="failed",
                progress="Failed",
                stages=result.get("stages") or [],
                processing_time=elapsed,
                error=result.get("error") or "Pipeline failed",
                metadata=meta,
            )
    except Exception as e:
        job_store.update_job(
            job_id,
            status="failed",
            progress="Failed",
            processing_time=time.time() - started,
            error=str(e),
        )


def _ensure_ready():
    if not pipeline_state.is_pipeline_ready():
        reason = pipeline_state.pipeline_error() or "Pipeline still loading"
        raise HTTPException(
            status_code=503,
            detail={"message": reason, "ready": False},
        )


@router.post("/tryon/async")
async def tryon_async(
    background_tasks: BackgroundTasks,
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    category: str = Form("upper_body"),
    steps: int = Form(30),
    guidance_scale: float = Form(2.0),
    seed: int = Form(42),
    enable_upscale: bool = Form(False),
    enable_face_restore: bool = Form(False),
    output_format: str = Form("png"),
    garment_description: str = Form(""),
):
    """Queue an async try-on job (used by the /test dashboard). Normal pipeline."""
    _ensure_ready()
    job_id = str(uuid.uuid4())
    person_path = _save_upload(person_image, "person")
    garment_path = _save_upload(garment_image, "garment")
    job_store.create_job(job_id)
    background_tasks.add_task(
        _run_tryon_job,
        job_id,
        person_path,
        garment_path,
        category,
        steps,
        guidance_scale,
        seed,
        enable_upscale,
        enable_face_restore,
        output_format,
        garment_description,
        False,
    )
    return {"job_id": job_id, "status": "queued", "pipeline_mode": "normal"}


@router.post("/tryon/hybrid")
async def tryon_hybrid_async(
    background_tasks: BackgroundTasks,
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    category: str = Form("upper_body"),
    steps: int = Form(30),
    guidance_scale: float = Form(2.0),
    seed: int = Form(42),
    enable_upscale: bool = Form(False),
    enable_face_restore: bool = Form(False),
    output_format: str = Form("png"),
    garment_description: str = Form(""),
):
    """Hybrid async job: NEW_ENGINE stages 1–3 + glamtech IDM stages 4–5.

    Used by the /test1 dashboard. Leaves the normal /tryon/async path unchanged.
    """
    _ensure_ready()
    job_id = str(uuid.uuid4())
    person_path = _save_upload(person_image, "person")
    garment_path = _save_upload(garment_image, "garment")
    job_store.create_job(job_id)
    background_tasks.add_task(
        _run_tryon_job,
        job_id,
        person_path,
        garment_path,
        category,
        steps,
        guidance_scale,
        seed,
        enable_upscale,
        enable_face_restore,
        output_format,
        garment_description,
        True,
    )
    return {"job_id": job_id, "status": "queued", "pipeline_mode": "hybrid"}


@router.post("/tryon")
async def tryon_sync(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    category: str = Form("upper_body"),
    steps: int = Form(30),
    guidance_scale: float = Form(2.0),
    seed: int = Form(42),
    enable_upscale: bool = Form(False),
    enable_face_restore: bool = Form(False),
    output_format: str = Form("png"),
    garment_description: str = Form(""),
):
    """Synchronous try-on (blocks until complete)."""
    _ensure_ready()
    job_id = str(uuid.uuid4())
    person_path = _save_upload(person_image, "person")
    garment_path = _save_upload(garment_image, "garment")
    job_store.create_job(job_id)

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        None,
        lambda: _run_tryon_job(
            job_id,
            person_path,
            garment_path,
            category,
            steps,
            guidance_scale,
            seed,
            enable_upscale,
            enable_face_restore,
            output_format,
            garment_description,
        ),
    )
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=500, detail="Job disappeared")
    return _publicize_job(job)


@router.post("/tryon/url")
async def tryon_from_url(
    background_tasks: BackgroundTasks,
    person_url: str = Form(...),
    garment_url: str = Form(...),
    category: str = Form("upper_body"),
    steps: int = Form(30),
    guidance_scale: float = Form(2.0),
    seed: int = Form(42),
    enable_upscale: bool = Form(False),
    enable_face_restore: bool = Form(False),
    output_format: str = Form("png"),
    garment_description: str = Form(""),
):
    """Try-on from remote image URLs (async)."""
    _ensure_ready()
    import httpx

    job_id = str(uuid.uuid4())
    temp = settings.TEMP_DIR
    temp.mkdir(parents=True, exist_ok=True)
    person_path = temp / f"person_{job_id}.png"
    garment_path = temp / f"garment_{job_id}.png"

    async with httpx.AsyncClient(follow_redirects=True, timeout=60.0) as client:
        for url, dest in ((person_url, person_path), (garment_url, garment_path)):
            resp = await client.get(url)
            if resp.status_code >= 400:
                raise HTTPException(status_code=400, detail=f"Failed to fetch {url}")
            dest.write_bytes(resp.content)

    job_store.create_job(job_id)
    background_tasks.add_task(
        _run_tryon_job,
        job_id,
        str(person_path),
        str(garment_path),
        category,
        steps,
        guidance_scale,
        seed,
        enable_upscale,
        enable_face_restore,
        output_format,
        garment_description,
    )
    return {"job_id": job_id, "status": "queued"}


@router.get("/tryon/status/{job_id}")
async def tryon_status(job_id: str):
    """Poll async job status."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _publicize_job(job)


@router.get("/tryon/result/{job_id}")
async def tryon_result(job_id: str):
    """Download final result image if completed."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "completed" or not job.get("result_path"):
        raise HTTPException(status_code=404, detail="Result not ready")
    path = Path(job["result_path"])
    if not path.exists():
        # job may store public URL path — resolve under outputs
        public = _public_path(job["result_path"])
        if public and public.startswith("/outputs/"):
            path = settings.OUTPUTS_DIR / public[len("/outputs/") :]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result file missing")
    return FileResponse(path)
