"""Visualization helpers for masks, heatmaps, and pose."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .io import ensure_dir


SKELETON_EDGES: List[Tuple[str, str]] = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 128),
    alpha: float = 0.45,
) -> np.ndarray:
    out = image.copy()
    m = mask.astype(bool)
    if not np.any(m):
        return out
    tint = np.zeros_like(out)
    tint[m] = color
    blended = cv2.addWeighted(out, 1 - alpha, tint, alpha, 0)
    out[m] = blended[m]
    contours, _ = cv2.findContours(
        m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, (0, 255, 255), 2)
    return out


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    norm = heatmap.astype(np.float32)
    if norm.max() > 0:
        norm = norm / norm.max()
    heat_u8 = (norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1 - alpha, colored, alpha, 0)


def draw_pose(
    image: np.ndarray,
    keypoints: Dict[str, Tuple[float, float]],
    edges: Optional[Sequence[Tuple[str, str]]] = None,
    confidences: Optional[Dict[str, float]] = None,
    min_conf: float = 0.3,
) -> np.ndarray:
    out = image.copy()
    edges = list(edges or SKELETON_EDGES)
    for a, b in edges:
        if a not in keypoints or b not in keypoints:
            continue
        if confidences is not None:
            if confidences.get(a, 0) < min_conf or confidences.get(b, 0) < min_conf:
                continue
        p1 = (int(keypoints[a][0]), int(keypoints[a][1]))
        p2 = (int(keypoints[b][0]), int(keypoints[b][1]))
        cv2.line(out, p1, p2, (255, 180, 0), 2)
    for name, (x, y) in keypoints.items():
        if confidences is not None and confidences.get(name, 0) < min_conf:
            continue
        cv2.circle(out, (int(x), int(y)), 4, (0, 0, 255), -1)
    return out


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )
    return out


def save_debug_panel(
    output_dir: str | Path,
    image: np.ndarray,
    initial_mask: np.ndarray,
    refined_mask: np.ndarray,
    leakage: np.ndarray,
    keypoints: Dict[str, Tuple[float, float]],
    confidences: Optional[Dict[str, float]] = None,
    extra_panels: Optional[Iterable[Tuple[str, np.ndarray]]] = None,
) -> Path:
    out_dir = ensure_dir(output_dir)
    panels = [
        _label(image, "input"),
        _label(overlay_mask(image, initial_mask), "initial mask"),
        _label(overlay_heatmap(image, leakage), "leakage heatmap"),
        _label(draw_pose(image, keypoints, confidences=confidences), "pose"),
        _label(overlay_mask(image, refined_mask, color=(80, 160, 255)), "refined mask"),
    ]
    if extra_panels:
        for title, panel in extra_panels:
            panels.append(_label(panel, title))

    h = max(p.shape[0] for p in panels)
    resized = []
    for p in panels:
        if p.shape[0] != h:
            scale = h / p.shape[0]
            p = cv2.resize(p, (int(p.shape[1] * scale), h))
        resized.append(p)

    # Arrange in rows of 3
    rows = []
    for i in range(0, len(resized), 3):
        chunk = resized[i : i + 3]
        while len(chunk) < 3:
            chunk.append(np.zeros_like(chunk[0]))
        rows.append(np.hstack(chunk))
    panel = np.vstack(rows)

    path = Path(out_dir) / "debug_panel.jpg"
    cv2.imwrite(str(path), panel)

    cv2.imwrite(str(Path(out_dir) / "initial_overlay.jpg"), overlay_mask(image, initial_mask))
    cv2.imwrite(
        str(Path(out_dir) / "refined_overlay.jpg"),
        overlay_mask(image, refined_mask, color=(80, 160, 255)),
    )
    cv2.imwrite(str(Path(out_dir) / "leakage_heatmap.jpg"), overlay_heatmap(image, leakage))
    return path
