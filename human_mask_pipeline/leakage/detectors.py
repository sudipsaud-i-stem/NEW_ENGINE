"""Stage 3: Parallel leakage detectors."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.mixture import GaussianMixture

from ..config import PipelineConfig
from ..pose.pose_estimator import PoseResult


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    m = float(arr.max())
    if m <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / m


def detect_edge_leakage(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    config: Optional[PipelineConfig] = None,
) -> np.ndarray:
    """Boundary should align with strong image edges; distance = leakage."""
    cfg = config or PipelineConfig()
    mask_u8 = (mask > 0).astype(np.uint8)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, cfg.canny_low, cfg.canny_high)

    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(mask_u8, kernel) - cv2.erode(mask_u8, kernel)
    boundary = np.clip(boundary, 0, 1).astype(np.uint8)

    # Distance from each pixel to nearest edge
    dist_to_edge = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    leakage = boundary.astype(np.float32) * dist_to_edge.astype(np.float32)

    # Also flag strong edges just outside mask (missed body contour)
    outside_near = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8)) - mask_u8
    missed = (outside_near > 0) & (edges > 0)
    leakage[missed] = np.maximum(leakage[missed], 0.6)

    return _normalize(leakage)


def detect_pose_leakage(
    mask: np.ndarray,
    pose: PoseResult,
    config: Optional[PipelineConfig] = None,
    min_conf: float = 0.35,
) -> np.ndarray:
    """Anatomical validator using keypoints + skeleton topology."""
    cfg = config or PipelineConfig()
    h, w = mask.shape[:2]
    leakage = np.zeros((h, w), dtype=np.float32)
    mask_u8 = (mask > 0).astype(np.uint8)

    if not pose.keypoints:
        return leakage

    # Rule 1: confident keypoints should lie inside the mask
    for name, (x, y) in pose.keypoints.items():
        if pose.confidences.get(name, 0.0) < min_conf:
            continue
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h and mask_u8[yi, xi] == 0:
            cv2.circle(leakage, (xi, yi), cfg.pose_keypoint_radius, 1.0, -1)

    # Rule 2: skeleton edges should mostly pass through the mask
    for p1_name, p2_name in pose.skeleton_edges:
        if p1_name not in pose.keypoints or p2_name not in pose.keypoints:
            continue
        if (
            pose.confidences.get(p1_name, 0.0) < min_conf
            or pose.confidences.get(p2_name, 0.0) < min_conf
        ):
            continue
        p1 = pose.keypoints[p1_name]
        p2 = pose.keypoints[p2_name]
        num = int(max(abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), 1))
        for t in np.linspace(0, 1, num):
            x = int(round(p1[0] + t * (p2[0] - p1[0])))
            y = int(round(p1[1] + t * (p2[1] - p1[1])))
            if 0 <= x < w and 0 <= y < h and mask_u8[y, x] == 0:
                leakage[y, x] = 1.0
                # thicken for region extraction
                y0, y1 = max(0, y - 2), min(h, y + 3)
                x0, x1 = max(0, x - 2), min(w, x + 3)
                leakage[y0:y1, x0:x1] = np.maximum(leakage[y0:y1, x0:x1], 0.8)

    # Rule 3: suspicious filled neighborhoods at joints (armpit / elbow / knee bleed)
    joint_names = [
        n
        for n in pose.keypoints
        if any(k in n for k in ("elbow", "knee", "shoulder", "hip", "wrist", "ankle"))
    ]
    r = cfg.joint_neighborhood
    for name in joint_names:
        if pose.confidences.get(name, 0.0) < min_conf:
            continue
        x, y = pose.keypoints[name]
        xi, yi = int(round(x)), int(round(y))
        y0, y1 = max(0, yi - r), min(h, yi + r)
        x0, x1 = max(0, xi - r), min(w, xi + r)
        roi = mask_u8[y0:y1, x0:x1]
        if roi.size == 0:
            continue
        fill = float(roi.mean())
        # Extremely dense fill near articulated joints often means background bleed
        if fill > 0.92:
            leakage[y0:y1, x0:x1] = np.maximum(leakage[y0:y1, x0:x1], 0.5)

    # Dilate sparse skeleton misses into usable error regions
    if leakage.max() > 0:
        leakage = cv2.GaussianBlur(leakage, (0, 0), 2.0)

    return _normalize(leakage)


def detect_appearance_leakage(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    config: Optional[PipelineConfig] = None,
) -> np.ndarray:
    """GMM foreground/background appearance disagreement on the boundary strip."""
    cfg = config or PipelineConfig()
    h, w = mask.shape[:2]
    mask_u8 = (mask > 0).astype(np.uint8)
    leakage = np.zeros((h, w), dtype=np.float32)

    fg_mask = cv2.erode(mask_u8, np.ones((15, 15), np.uint8))
    bg_ring = cv2.dilate(mask_u8, np.ones((25, 25), np.uint8))
    bg_mask = (bg_ring == 0).astype(np.uint8)

    fg_pixels = image_bgr[fg_mask > 0].reshape(-1, 3)
    bg_pixels = image_bgr[bg_mask > 0].reshape(-1, 3)

    if len(fg_pixels) < 50 or len(bg_pixels) < 50:
        return leakage

    # Subsample for speed
    rng = np.random.default_rng(0)
    if len(fg_pixels) > 5000:
        fg_pixels = fg_pixels[rng.choice(len(fg_pixels), 5000, replace=False)]
    if len(bg_pixels) > 5000:
        bg_pixels = bg_pixels[rng.choice(len(bg_pixels), 5000, replace=False)]

    n = min(cfg.gmm_components, max(1, len(fg_pixels) // 20), max(1, len(bg_pixels) // 20))
    try:
        fg_gmm = GaussianMixture(n_components=n, covariance_type="diag", random_state=0)
        bg_gmm = GaussianMixture(n_components=n, covariance_type="diag", random_state=0)
        fg_gmm.fit(fg_pixels.astype(np.float32))
        bg_gmm.fit(bg_pixels.astype(np.float32))
    except Exception:
        return leakage

    boundary = cv2.dilate(mask_u8, np.ones((5, 5), np.uint8)) - cv2.erode(
        mask_u8, np.ones((5, 5), np.uint8)
    )
    boundary = np.clip(boundary, 0, 1).astype(np.uint8)
    ys, xs = np.where(boundary > 0)
    if len(xs) == 0:
        return leakage

    boundary_pixels = image_bgr[ys, xs].astype(np.float32)
    fg_score = fg_gmm.score_samples(boundary_pixels)
    bg_score = bg_gmm.score_samples(boundary_pixels)
    # Softmax-like bg probability
    scores = np.stack([fg_score, bg_score], axis=1)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    bg_prob = exp[:, 1] / np.clip(exp.sum(axis=1), 1e-8, None)

    # For FG-labeled boundary pixels, high bg_prob => leakage
    # For BG-labeled boundary pixels, high fg_prob => hole
    is_fg = mask_u8[ys, xs] > 0
    local = np.where(is_fg, bg_prob, 1.0 - bg_prob)
    leakage[ys, xs] = local.astype(np.float32)
    return _normalize(leakage)


class FlorenceVLMValidator:
    """Optional Florence-2 semantic consistency checker (lazy-loaded)."""

    def __init__(self, model_id: str, device: str):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, trust_remote_code=True, torch_dtype=torch.float16
                if self.device == "cuda"
                else torch.float32,
            ).to(self.device)
            self._model.eval()
            return True
        except Exception as exc:
            print(f"[vlm] Florence-2 unavailable, skipping: {exc}")
            return False

    def region_disagreement(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        pose: PoseResult,
    ) -> np.ndarray:
        """Compare mask coverage around major body regions vs Florence caption cues."""
        h, w = mask.shape[:2]
        leakage = np.zeros((h, w), dtype=np.float32)
        if not self._ensure_loaded():
            return leakage

        from PIL import Image
        import torch

        # Sample a few body-part crops using pose boxes
        regions = self._body_regions(pose, w, h)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask_u8 = (mask > 0).astype(np.uint8)

        for name, (x1, y1, x2, y2) in regions.items():
            crop = rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_mask = mask_u8[y1:y2, x1:x2]
            fill = float(crop_mask.mean()) if crop_mask.size else 0.0

            prompt = f"<CAPTION>"
            pil = Image.fromarray(crop)
            inputs = self._processor(text=prompt, images=pil, return_tensors="pt")
            inputs = {
                k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()
            }
            try:
                with torch.inference_mode():
                    ids = self._model.generate(
                        **inputs,
                        max_new_tokens=32,
                        num_beams=1,
                        do_sample=False,
                    )
                text = self._processor.batch_decode(ids, skip_special_tokens=False)[0].lower()
            except Exception:
                continue

            bg_words = ("background", "wall", "floor", "sky", "chair", "sofa", "table", "room")
            body_words = (
                "person",
                "man",
                "woman",
                "arm",
                "hand",
                "leg",
                "face",
                "hair",
                "shirt",
                "dress",
                "pants",
                "body",
            )
            mentions_bg = any(w in text for w in bg_words)
            mentions_body = any(w in text for w in body_words)

            # High fill but caption focuses on background → leakage
            if fill > 0.55 and mentions_bg and not mentions_body:
                leakage[y1:y2, x1:x2] = np.maximum(leakage[y1:y2, x1:x2], 0.8)
            # Low fill but caption is clearly a body part → hole
            if fill < 0.25 and mentions_body:
                leakage[y1:y2, x1:x2] = np.maximum(leakage[y1:y2, x1:x2], 0.7)

        return _normalize(leakage)

    @staticmethod
    def _body_regions(
        pose: PoseResult, w: int, h: int
    ) -> Dict[str, Tuple[int, int, int, int]]:
        def box_from(names: List[str], pad: int = 30) -> Optional[Tuple[int, int, int, int]]:
            pts = []
            for n in names:
                if n in pose.keypoints and pose.confidences.get(n, 0) >= 0.3:
                    pts.append(pose.keypoints[n])
            if not pts:
                return None
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1 = max(0, int(min(xs) - pad))
            y1 = max(0, int(min(ys) - pad))
            x2 = min(w, int(max(xs) + pad))
            y2 = min(h, int(max(ys) + pad))
            if x2 <= x1 or y2 <= y1:
                return None
            return x1, y1, x2, y2

        regions = {}
        mapping = {
            "head": ["nose", "left_eye", "right_eye", "left_ear", "right_ear"],
            "torso": ["left_shoulder", "right_shoulder", "left_hip", "right_hip"],
            "left_arm": ["left_shoulder", "left_elbow", "left_wrist"],
            "right_arm": ["right_shoulder", "right_elbow", "right_wrist"],
            "left_leg": ["left_hip", "left_knee", "left_ankle"],
            "right_leg": ["right_hip", "right_knee", "right_ankle"],
        }
        for name, kps in mapping.items():
            b = box_from(kps)
            if b is not None:
                regions[name] = b
        return regions


_vlm_singleton: Optional[FlorenceVLMValidator] = None


def detect_vlm_leakage(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    pose: PoseResult,
    config: Optional[PipelineConfig] = None,
) -> np.ndarray:
    """Optional VLM semantic consistency checker."""
    global _vlm_singleton
    cfg = config or PipelineConfig()
    h, w = mask.shape[:2]
    if not cfg.enable_vlm:
        return np.zeros((h, w), dtype=np.float32)

    device = cfg.device or ("cuda" if _torch_cuda() else "cpu")
    if _vlm_singleton is None:
        _vlm_singleton = FlorenceVLMValidator(cfg.florence_model, device)
    return _vlm_singleton.region_disagreement(image_bgr, mask, pose)


def _torch_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False
