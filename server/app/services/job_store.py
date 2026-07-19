"""In-memory job status store for async try-on requests."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}


def create_job(job_id: str) -> Dict[str, Any]:
    job = {
        "job_id": job_id,
        "status": "queued",
        "progress": "Waiting to start",
        "created_at": time.time(),
        "updated_at": time.time(),
        "result_path": None,
        "multiview_paths": [],
        "quality_score": None,
        "stages": [],
        "error": None,
        "processing_time": None,
        "metadata": {},
    }
    with _lock:
        _jobs[job_id] = job
    return job


def update_job(job_id: str, **fields) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updated_at"] = time.time()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None
