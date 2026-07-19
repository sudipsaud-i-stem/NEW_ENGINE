"""Image upload endpoints."""

import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.config import settings

router = APIRouter()

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}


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


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """Upload a single image to temp storage."""
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported type: {file.content_type}")
    path = _save_upload(file, "upload")
    return {"path": path, "filename": Path(path).name}


@router.post("/upload/batch")
async def upload_batch(files: list[UploadFile] = File(...)):
    """Upload multiple images."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    paths = [_save_upload(f, "batch") for f in files]
    return {"paths": paths, "count": len(paths)}
