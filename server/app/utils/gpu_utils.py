"""
GPU Management Utilities
=========================
GPU memory management, monitoring, and optimization utilities.
"""

import torch
import threading
from typing import Dict, Any, Optional
from contextlib import contextmanager

from app.config import settings


class GPUManager:
    """
    Manages GPU resources and memory.
    Provides utilities for monitoring and optimization.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not hasattr(self, 'initialized'):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.cuda_available = torch.cuda.is_available()
            self.initialized = True
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get GPU information.
        
        Returns:
            Dict with GPU details
        """
        info = {
            "available": self.cuda_available,
            "device": str(self.device),
        }
        
        if self.cuda_available:
            props = torch.cuda.get_device_properties(0)
            info.update({
                "device_name": props.name,
                "cuda_version": torch.version.cuda,
                "total_memory_gb": round(props.total_memory / (1024**3), 2),
                "major_cc": props.major,
                "minor_cc": props.minor,
                "multi_processor_count": props.multi_processor_count,
            })
            
            # Current memory stats
            if torch.cuda.is_initialized():
                info["memory_allocated_gb"] = round(
                    torch.cuda.memory_allocated() / (1024**3), 2
                )
                info["memory_reserved_gb"] = round(
                    torch.cuda.memory_reserved() / (1024**3), 2
                )
                info["memory_free_gb"] = round(
                    (props.total_memory - torch.cuda.memory_allocated()) / (1024**3), 2
                )
        
        return info
    
    def get_memory_usage(self) -> Dict[str, float]:
        """
        Get current memory usage in GB.
        
        Returns:
            Dict with memory statistics
        """
        if not self.cuda_available:
            return {"allocated": 0, "reserved": 0, "free": 0}
        
        return {
            "allocated": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "reserved": round(torch.cuda.memory_reserved() / (1024**3), 2),
            "free": round(
                (torch.cuda.get_device_properties(0).total_memory - 
                 torch.cuda.memory_allocated()) / (1024**3), 2
            )
        }
    
    def clear_cache(self):
        """Clear GPU memory cache."""
        if self.cuda_available:
            torch.cuda.empty_cache()
    
    def synchronize(self):
        """Synchronize GPU operations."""
        if self.cuda_available:
            torch.cuda.synchronize()
    
    def cleanup(self):
        """Full GPU cleanup."""
        if self.cuda_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    def is_available(self) -> bool:
        """Check if CUDA is available."""
        return self.cuda_available
    
    def get_device(self) -> torch.device:
        """Get current device."""
        return self.device
    
    def get_optimal_batch_size(self) -> int:
        """
        Calculate optimal batch size based on available memory.
        
        Returns:
            int: Recommended batch size
        """
        if not self.cuda_available:
            return 1
        
        free_memory = torch.cuda.get_device_properties(0).total_memory - \
                      torch.cuda.memory_allocated()
        free_gb = free_memory / (1024**3)
        
        # Conservative estimate: ~4GB per image at 1024x1024
        if free_gb > 16:
            return 4
        elif free_gb > 12:
            return 2
        elif free_gb > 8:
            return 1
        else:
            return 1
    
    @staticmethod
    @contextmanager
    def managed_device():
        """
        Context manager for GPU operations with automatic cleanup.

        Usage:
            with GPUManager.managed_device():
                # GPU operations
                pass
        """
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()


@contextmanager
def gpu_memory_manager():
    """
    Context manager that tracks and manages GPU memory.
    
    Usage:
        with gpu_memory_manager():
            # Your GPU code here
            pass
    """
    manager = GPUManager()
    
    if manager.cuda_available:
        torch.cuda.reset_peak_memory_stats()
        start_mem = torch.cuda.memory_allocated()
    
    try:
        yield manager
    finally:
        if manager.cuda_available:
            end_mem = torch.cuda.memory_allocated()
            peak_mem = torch.cuda.max_memory_allocated()
            
            print(f"GPU Memory: Start={start_mem/(1024**2):.1f}MB, "
                  f"End={end_mem/(1024**2):.1f}MB, "
                  f"Peak={peak_mem/(1024**2):.1f}MB")
            
            torch.cuda.empty_cache()


def optimize_for_inference(model: torch.nn.Module) -> torch.nn.Module:
    """
    Optimize model for inference.
    
    Args:
        model: PyTorch model
        
    Returns:
        Optimized model
    """
    model.eval()
    
    # Disable gradient computation
    for param in model.parameters():
        param.requires_grad = False
    
    # Compile model if PyTorch 2.0+
    if hasattr(torch, 'compile'):
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except:
            pass
    
    return model


def get_dtype() -> torch.dtype:
    """
    Get optimal dtype based on GPU capabilities.
    
    Returns:
        torch.dtype: Recommended data type
    """
    if not torch.cuda.is_available():
        return torch.float32
    
    if settings.MIXED_PRECISION == "fp16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    elif settings.MIXED_PRECISION == "fp16":
        return torch.float16
    else:
        return torch.float32
