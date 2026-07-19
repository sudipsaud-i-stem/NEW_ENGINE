"""
Application Configuration
=========================
All settings centralized with Pydantic Settings.
South-Asia VTON upgrade: DINOv2, PuLID, Mask2Former, SUPIR.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Project paths
    PROJECT_DIR: Path = Path(__file__).parent.parent
    MODELS_DIR: Path = Field(default=PROJECT_DIR / "models")
    OUTPUTS_DIR: Path = Field(default=PROJECT_DIR / "outputs")
    TEMP_DIR: Path = Field(default=PROJECT_DIR / "temp")
    LOGS_DIR: Path = Field(default=PROJECT_DIR / "logs")

    # GPU Settings
    CUDA_DEVICE: int = Field(default=0)
    MAX_WORKERS: int = Field(default=4)
    MIXED_PRECISION: str = Field(default="fp16")
    ENABLE_XFORMERS: bool = Field(default=True)
    ENABLE_VAE_SLICING: bool = Field(default=True)
    ATTENTION_SLICING: str = Field(default="auto")

    # Quality Settings
    QUALITY_THRESHOLD: float = Field(default=0.85, ge=0.0, le=1.0)
    MAX_RETRY_ATTEMPTS: int = Field(default=3, ge=1, le=10)

    # Feature Flags
    ENABLE_POSE_LOCK: bool = Field(default=True)
    ENABLE_FACE_RESTORE: bool = Field(default=False)
    ENABLE_QUALITY_CHECK: bool = Field(default=True)
    ENABLE_MULTIVIEW: bool = Field(default=False)  # Paused — focus on core try-on
    ENABLE_PULID: bool = Field(default=True)
    ENABLE_DINOV2_GARMENT: bool = Field(default=False)  # use stock CLIP IP-Adapter by default
    ENABLE_GARMENT_INJECTION: bool = Field(default=False)  # multi-stage U-Net hooks
    ENABLE_SUPIR: bool = Field(default=False)  # SDXL Tile refine — heavy, off for 24GB L4
    ENABLE_SKIN_CORRECTION: bool = Field(default=True)
    ENABLE_GARMENT_BG_REMOVAL: bool = Field(default=True)  # rembg flat-lay isolation

    # Model Paths
    IDM_VTON_MODEL_PATH: str = Field(default="")
    CONTROLNET_MODEL_PATH: str = Field(default="")
    CONTROLNET_TILE_MODEL_PATH: str = Field(default="")
    GFPGAN_MODEL_PATH: str = Field(default="")
    REAL_ESRGAN_MODEL_PATH: str = Field(default="")
    CODE_FORMER_MODEL_PATH: str = Field(default="")
    MASK2FORMER_MODEL_PATH: str = Field(default="")
    VIT_MATTING_MODEL_PATH: str = Field(default="")
    SUPIR_MODEL_PATH: str = Field(default="")
    SDXL_PHOTOREAL_MODEL: str = Field(default="RunDiffusion/Juggernaut-XL-v9")

    # SUPIR output
    SUPIR_TARGET_WIDTH: int = Field(default=3072)

    # PuLID
    PULID_STRENGTH: float = Field(default=0.85, ge=0.0, le=1.0)

    # Server Settings
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)
    LOG_LEVEL: str = Field(default="info")

    # Redis Cache
    REDIS_URL: str = Field(default="")
    CACHE_TTL: int = Field(default=3600)

    # Cloud Storage
    S3_ENDPOINT: str = Field(default="")
    S3_ACCESS_KEY: str = Field(default="")
    S3_SECRET_KEY: str = Field(default="")
    S3_BUCKET_NAME: str = Field(default="glamtech-vton")

    # Security
    API_KEY: str = Field(default="")
    RATE_LIMIT_PER_MINUTE: int = Field(default=10)

    # Output Settings
    MAX_IMAGE_SIZE: int = Field(default=4096)
    DEFAULT_OUTPUT_FORMAT: str = Field(default="png")

    # Inference Settings
    NUM_INFERENCE_STEPS: int = Field(default=50, ge=20, le=100)
    GUIDANCE_SCALE: float = Field(default=7.5, ge=1.0, le=20.0)
    SEED: int = Field(default=42)

    # Face Settings
    FACE_SIMILARITY_THRESHOLD: float = Field(default=0.92, ge=0.0, le=1.0)
    CODEFORMER_FIDELITY: float = Field(default=0.5, ge=0.0, le=1.0)

    # Skin correction
    SKIN_CORRECTION_STRENGTH: float = Field(default=0.65, ge=0.0, le=1.0)

    # Pose Settings
    POSE_PRESERVATION_STRENGTH: float = Field(default=0.9, ge=0.0, le=1.0)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global settings instance
settings = Settings()

# Resolve relative paths to absolute (survives os.chdir in ML code)
settings.PROJECT_DIR = settings.PROJECT_DIR.resolve()
settings.MODELS_DIR = Path(settings.MODELS_DIR).resolve()
settings.OUTPUTS_DIR = Path(settings.OUTPUTS_DIR).resolve()
settings.TEMP_DIR = Path(settings.TEMP_DIR).resolve()
settings.LOGS_DIR = Path(settings.LOGS_DIR).resolve()
settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)

# IDM-VTON standard input size (width x height)
VTON_WIDTH = 768
VTON_HEIGHT = 1024

# GPU Memory Configuration
GPU_CONFIG = {
    "enable_xformers": settings.ENABLE_XFORMERS,
    "enable_vae_slicing": settings.ENABLE_VAE_SLICING,
    "attention_slicing": settings.ATTENTION_SLICING,
    "mixed_precision": settings.MIXED_PRECISION,
}

# Model URLs for downloading
MODEL_URLS = {
    "idm_vton": "https://huggingface.co/yisol/IDM-VTON",
    "controlnet_openpose": "https://huggingface.co/lllyasviel/control_v11p_sd15_openpose",
    "controlnet_tile": "https://huggingface.co/xinsir/controlnet-tile-sdxl-1.0",
    "realesrgan": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x4plus.pth",
    "codeformer": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    "dinov2": "https://github.com/facebookresearch/dinov2",
    "dwpose": "https://huggingface.co/yzd-v/DWPose",
}
