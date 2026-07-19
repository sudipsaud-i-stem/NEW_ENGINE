"""
Per-job pipeline logging
========================
Writes outputs/{job_id}/pipeline.log with stage events, warnings, and tracebacks.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import settings

_current: contextvars.ContextVar[Optional["JobLogger"]] = contextvars.ContextVar(
    "job_logger", default=None
)

_loggers: dict[str, logging.Logger] = {}


def get_job_logger(job_id: str) -> "JobLogger":
    """Bind and return logger for this job (one log file per job)."""
    jl = JobLogger(job_id)
    _current.set(jl)
    return jl


def current_job_logger() -> Optional["JobLogger"]:
    return _current.get()


class JobLogger:
    """File + console logger for a single try-on job."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.log_path = Path(settings.OUTPUTS_DIR) / job_id / "pipeline.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = self._build_logger()

    def _build_logger(self) -> logging.Logger:
        if self.job_id in _loggers:
            return _loggers[self.job_id]

        logger = logging.getLogger(f"vton.job.{self.job_id}")
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()
        logger.propagate = False

        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        fh = logging.FileHandler(self.log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        # Console stays quiet — pipeline emits short status lines; full detail in file only.
        _loggers[self.job_id] = logger
        return logger

    def _write(self, level: str, message: str):
        getattr(self._logger, level.lower(), self._logger.info)(message)

    def info(self, message: str):
        self._write("info", message)

    def warning(self, message: str):
        self._write("warning", message)

    def error(self, message: str):
        self._write("error", message)

    def debug(self, message: str):
        self._write("debug", message)

    def stage_start(self, stage_num: int, name: str, detail: str = ""):
        msg = f"── Stage {stage_num}: {name} ──"
        if detail:
            msg += f" | {detail}"
        self.info(msg)

    def stage_ok(self, stage_num: int, name: str, detail: str = "", ms: float = 0):
        tail = f" ({ms:.0f}ms)" if ms else ""
        self.info(f"✅ Stage {stage_num} {name}{tail}" + (f" — {detail}" if detail else ""))

    def stage_warn(self, stage_num: int, name: str, detail: str):
        self.warning(f"⚠️ Stage {stage_num} {name}: {detail}")

    def stage_fail(self, stage_num: int, name: str, exc: BaseException):
        self.error(f"❌ Stage {stage_num} {name} FAILED: {exc}")
        if exc.__traceback__ is not None:
            self._logger.error(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            )

    def exception(self, context: str, exc: BaseException):
        self.error(f"❌ {context}: {exc}")
        self._logger.error(traceback.format_exc())

    def header(self, title: str):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.info("=" * 60)
        self.info(f"{title} | job={self.job_id} | {ts}")
        self.info("=" * 60)

    def footer(self, success: bool, detail: str = ""):
        status = "COMPLETE" if success else "FAILED"
        self.info("=" * 60)
        self.info(f"Pipeline {status}" + (f" — {detail}" if detail else ""))
        self.info(f"Log file: {self.log_path}")
        self.info("=" * 60)
