"""
FastAPI Application Entry Point
================================
Main application with middleware, routing, and lifecycle management.
"""

import app.utils.numpy_compat  # noqa: F401 — must run before ML imports

import os
import time
import uuid
import warnings
from contextlib import asynccontextmanager

# Quiet noisy third-party logs in the terminal
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*SymbolDatabase.GetPrototype.*")

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.config import settings
from app.api.endpoints import health, tryon, upload
from app.utils.gpu_utils import GPUManager
from app.services.cache import CacheService
from app.services.storage import StorageService
from app.services import pipeline_state
from app.api.endpoints.tryon import create_pipeline

# Prometheus metrics
REQUEST_COUNT = Counter(
    'vton_request_total',
    'Total requests',
    ['method', 'endpoint', 'status']
)
REQUEST_DURATION = Histogram(
    'vton_request_duration_seconds',
    'Request duration',
    ['method', 'endpoint']
)
ACTIVE_REQUESTS = Counter(
    'vton_active_requests',
    'Currently active requests'
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    import asyncio

    print("🚀 Starting GlamTech VTON Engine...")

    gpu_manager = GPUManager()
    gpu_info = gpu_manager.get_info()
    print(f"GPU Info: {gpu_info}")

    app.state.cache = CacheService()
    app.state.storage = StorageService()
    app.state.gpu_manager = gpu_manager
    app.state.pipeline = None
    app.state.pipeline_ready = False
    app.state.pipeline_error = None

    print("✅ Core services initialized")
    print("📥 Loading VTON pipeline + IDM-VTON (first start may take 15–40 min)...", flush=True)

    def _load_pipeline():
        pipeline = create_pipeline()
        pipeline_state.set_pipeline(pipeline)
        return pipeline

    loop = asyncio.get_event_loop()
    try:
        app.state.pipeline = await loop.run_in_executor(None, _load_pipeline)
        app.state.pipeline_ready = True
        print("✅ VTON pipeline ready — accepting try-on jobs", flush=True)
    except Exception as e:
        pipeline_state.set_pipeline_error(str(e))
        app.state.pipeline_error = str(e)
        print(f"❌ VTON pipeline failed to load: {e}", flush=True)

    yield

    print("🛑 Shutting down GlamTech VTON Engine...")
    gpu_manager.cleanup()
    print("✅ Cleanup complete")


# Create FastAPI app
app = FastAPI(
    title="GlamTech VTON API",
    description="Production Virtual Try-On Engine with 7-stage pipeline",
    version="1.0.0",
    lifespan=lifespan
)

# Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Collect Prometheus metrics for each request."""
    start_time = time.time()
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    
    response = await call_next(request)
    
    duration = time.time() - start_time
    REQUEST_DURATION.labels(
        method=request.method,
        endpoint=request.url.path
    ).observe(duration)
    
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    
    response.headers["X-Request-ID"] = request_id
    return response


@app.middleware("http")
async def error_handling_middleware(request: Request, call_next):
    """Global error handling."""
    try:
        return await call_next(request)
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unhandled error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": getattr(request.state, 'request_id', 'unknown')
            }
        )


# Include routers
app.include_router(health.router, prefix="/api/v1", tags=["health"])
app.include_router(tryon.router, prefix="/api/v1", tags=["tryon"])
app.include_router(upload.router, prefix="/api/v1", tags=["upload"])

static_dir = settings.PROJECT_DIR / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(settings.OUTPUTS_DIR)), name="outputs")


@app.get("/test")
async def test_dashboard():
    """Serve the HTML pipeline test dashboard (normal glamtech pipeline)."""
    test_file = static_dir / "test.html"
    if test_file.exists():
        return FileResponse(test_file)
    return JSONResponse(status_code=404, content={"error": "test.html not found"})


@app.get("/test1")
async def test1_hybrid_dashboard():
    """Hybrid tester: NEW_ENGINE stages 1–3 + glamtech stages 4–5 + analysis."""
    test_file = static_dir / "test1.html"
    if test_file.exists():
        return FileResponse(test_file)
    return JSONResponse(status_code=404, content={"error": "test1.html not found"})


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "GlamTech VTON API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
        "test_dashboard": "/test",
        "test1_hybrid_dashboard": "/test1",
        "pipelines": {
            "normal": "POST /api/v1/tryon/async — full glamtech stages 1–7",
            "hybrid": "POST /api/v1/tryon/hybrid — NEW_ENGINE 1–3 + IDM 4–5",
        },
    }


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest()
