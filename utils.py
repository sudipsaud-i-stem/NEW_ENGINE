"""Utility functions for the VTON Pipeline"""
import cv2
import numpy as np
from PIL import Image
import torch
import os
import hashlib
from typing import Tuple, Optional, List, Dict, Any
import logging

from config import PERSON_IMAGE_SIZE, GARMENT_IMAGE_SIZE, OUTPUT_DIR, CACHE_DIR, USE_CACHE, VERBOSE, DEVICE

logging.basicConfig(level=logging.INFO if VERBOSE else logging.WARNING)
logger = logging.getLogger("VTON")


def log(msg):
    if VERBOSE:
        logger.info(msg)


def get_image_hash(image):
    return hashlib.md5(image.tobytes()).hexdigest()[:12]


def load_image(path, size=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_LANCZOS4)
    return img


def save_image(image, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if image.ndim == 2:
        img_to_save = image
    elif image.ndim == 3 and image.shape[2] == 3:
        img_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        img_to_save = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    else:
        raise ValueError(f"Unsupported image shape for save_image: {image.shape}")
    cv2.imwrite(path, img_to_save)
    log(f"Saved: {path}")


def resize_image(image, size):
    return cv2.resize(image, size, interpolation=cv2.INTER_LANCZOS4)


def normalize_image(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    img = image.astype(np.float32) / 255.0
    img = (img - np.array(mean)) / np.array(std)
    return img


def denormalize_image(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu().numpy()
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.shape[0] == 3:
        tensor = np.transpose(tensor, (1, 2, 0))
    img = tensor * np.array(std) + np.array(mean)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def tensor_to_image(tensor):
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.shape[0] == 3:
        tensor = tensor.permute(1, 2, 0)
    img = tensor.cpu().numpy()
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def image_to_tensor(image, device=DEVICE):
    img = image.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    tensor = torch.from_numpy(img).unsqueeze(0).to(device)
    return tensor


def create_colored_mask(mask, num_classes=20):
    np.random.seed(42)
    colors = np.random.randint(0, 255, (num_classes, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]
    colored = colors[mask.astype(np.int32)]
    return colored


def overlay_mask(image, mask, alpha=0.5):
    colored_mask = create_colored_mask(mask)
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    return overlay


def morphological_smooth(mask, blur_radius=15):
    # Keep binary masks stable in uint8 [0,255]
    if blur_radius is None or blur_radius <= 1:
        return ((mask > 0).astype(np.uint8) * 255)

    if blur_radius % 2 == 0:
        blur_radius += 1

    mask_f = (mask > 0).astype(np.float32) * 255.0
    mask_smooth = cv2.GaussianBlur(mask_f, (blur_radius, blur_radius), 0)
    mask_smooth = (mask_smooth >= 127.0).astype(np.uint8) * 255

    # Small close to remove tiny pinholes without large growth
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_smooth = cv2.morphologyEx(mask_smooth, cv2.MORPH_CLOSE, kernel)
    return mask_smooth


def get_cache_path(key, suffix=".npy"):
    return os.path.join(CACHE_DIR, f"{key}{suffix}")


def load_from_cache(key):
    if not USE_CACHE:
        return None
    cache_file = get_cache_path(key, ".npz")
    if os.path.exists(cache_file):
        log(f"Cache hit: {key}")
        data = np.load(cache_file, allow_pickle=True)
        return {k: data[k] for k in data.files}
    return None


def save_to_cache(key, data):
    if not USE_CACHE:
        return
    cache_file = get_cache_path(key, ".npz")
    np.savez_compressed(cache_file, **data)
    log(f"Cached: {key}")


def free_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        log("GPU memory freed")


def get_gpu_memory():
    if not torch.cuda.is_available():
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "total_gb": 0.0,
            "free_gb": 0.0,
        }
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return {
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "total_gb": round(total, 2),
        "free_gb": round(total - allocated, 2)
    }


def print_gpu_status():
    mem = get_gpu_memory()
    log(f"GPU Memory - Allocated: {mem['allocated_gb']}GB | Free: {mem['free_gb']}GB | Total: {mem['total_gb']}GB")


def draw_keypoints(image, keypoints, connections=None):
    img = image.copy()
    h, w = img.shape[:2]
    if connections is None:
        connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)
        ]
    for start, end in connections:
        if start < len(keypoints) and end < len(keypoints):
            pt1 = tuple(keypoints[start].astype(int))
            pt2 = tuple(keypoints[end].astype(int))
            if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                cv2.line(img, pt1, pt2, (0, 255, 0), 2)
    for i, kp in enumerate(keypoints):
        x, y = int(kp[0]), int(kp[1])
        if x > 0 and y > 0:
            cv2.circle(img, (x, y), 4, (255, 0, 0), -1)
            cv2.putText(img, str(i), (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    return img


def blend_images(background, foreground, mask):
    mask_3ch = np.stack([mask] * 3, axis=-1).astype(np.float32) / 255.0
    blended = background.astype(np.float32) * (1 - mask_3ch) + foreground.astype(np.float32) * mask_3ch
    return blended.astype(np.uint8)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
