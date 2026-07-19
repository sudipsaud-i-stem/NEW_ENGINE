"""Stage 2: Garment Image Understanding - Extracts garment mask and attributes."""
import os
import re
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch

from config import (
    DEVICE,
    GARMENT_CACHE_VERSION,
    GARMENT_CATEGORIES,
    GARMENT_IMAGE_SIZE,
    GARMENT_MODELS,
    NECK_TYPES,
    SLEEVE_TYPES,
)
from utils import (
    ensure_dir,
    free_gpu_memory,
    get_image_hash,
    load_from_cache,
    load_image,
    log,
    morphological_smooth,
    normalize_image,
    print_gpu_status,
    resize_image,
    save_image,
    save_to_cache,
)


class GarmentSegmenter:
    """BiRefNet garment segmentation with rembg/GrabCut fallbacks.

    BiRefNet is a high-resolution dichotomous segmentation model that reliably
    separates pale/white garments from white studio backgrounds where border
    color statistics (GrabCut prior) collapse.
    """

    def __init__(self, device: str = DEVICE):
        self.device = device
        self.model: Any | None = None
        self.model_name = GARMENT_MODELS.get("birefnet", {}).get(
            "model_name", "ZhengPeng7/BiRefNet"
        )
        self.use_fallback = False

    def load(self) -> "GarmentSegmenter":
        if self.model is not None or self.use_fallback:
            return self
        try:
            from transformers import AutoModelForImageSegmentation

            log(f"Loading BiRefNet garment segmenter: {self.model_name}")
            self.model = AutoModelForImageSegmentation.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            self.model.to(self.device).eval()
            log("BiRefNet garment segmenter loaded")
        except Exception as exc:
            log(f"BiRefNet unavailable ({exc}); enabling fallback segmentation")
            self.model = None
            self.use_fallback = True
        return self

    def unload(self) -> None:
        self.model = None
        free_gpu_memory()

    def _border_mask(self, h: int, w: int, ratio: float = 0.06) -> np.ndarray:
        border = max(6, int(round(min(h, w) * ratio)))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[:border, :] = 255
        mask[-border:, :] = 255
        mask[:, :border] = 255
        mask[:, -border:] = 255
        return mask

    def _center_prior_mask(self, h: int, w: int) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, int(round(h * 0.52)))
        axes = (max(12, int(round(w * 0.32))), max(12, int(round(h * 0.42))))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        return mask

    def _foreground_distance_mask(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = self._border_mask(h, w)
        bg_pixels = lab[border > 0].reshape(-1, 3)
        if len(bg_pixels) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        bg_mean = bg_pixels.mean(axis=0)
        bg_std = bg_pixels.std(axis=0)
        bg_std = np.clip(bg_std, 6.0, None)

        diff = (lab - bg_mean[None, None, :]) / bg_std[None, None, :]
        distance = np.sqrt(np.sum(diff * diff, axis=2))
        distance = cv2.GaussianBlur(distance, (5, 5), 0)
        distance_u8 = np.empty((h, w), dtype=np.float32)
        cv2.normalize(distance, distance_u8, 0, 255, cv2.NORM_MINMAX)
        distance_u8 = distance_u8.astype(np.uint8)
        otsu_threshold, thresholded = cv2.threshold(
            distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        center_prior = self._center_prior_mask(h, w)
        confident = np.where(
            (distance_u8 >= max(140.0, float(otsu_threshold) + 12.0)) & (center_prior > 0),
            255,
            0,
        ).astype(np.uint8)

        if int(np.count_nonzero(confident)) < int(h * w * 0.015):
            confident = cv2.bitwise_and(thresholded, center_prior)

        mask = cv2.bitwise_or(thresholded, confident)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask[border > 0] = 0
        return mask

    def _build_grabcut_prior(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        border = self._border_mask(h, w)
        center_prior = self._center_prior_mask(h, w)
        distance_mask = self._foreground_distance_mask(image)

        gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[border > 0] = cv2.GC_BGD
        gc_mask[distance_mask > 0] = cv2.GC_PR_FGD

        confident = cv2.bitwise_and(distance_mask, center_prior)
        if int(np.count_nonzero(confident)) < int(h * w * 0.02):
            confident = center_prior
        gc_mask[confident > 0] = cv2.GC_FGD
        return gc_mask, distance_mask

    def _select_primary_component(self, mask: np.ndarray) -> np.ndarray:
        if int(np.count_nonzero(mask)) == 0:
            return mask

        h, w = mask.shape
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            return mask

        center_x = w * 0.5
        center_y = h * 0.52
        best_label = 0
        best_score = -1.0
        for label_idx in range(1, num_labels):
            area = float(stats[label_idx, cv2.CC_STAT_AREA])
            if area < h * w * 0.002:
                continue
            x = float(stats[label_idx, cv2.CC_STAT_LEFT])
            y = float(stats[label_idx, cv2.CC_STAT_TOP])
            bw = float(stats[label_idx, cv2.CC_STAT_WIDTH])
            bh = float(stats[label_idx, cv2.CC_STAT_HEIGHT])
            cx = x + bw * 0.5
            cy = y + bh * 0.5
            distance_penalty = ((cx - center_x) / max(w, 1)) ** 2 + ((cy - center_y) / max(h, 1)) ** 2
            score = area - distance_penalty * h * w * 0.2
            if score > best_score:
                best_score = score
                best_label = label_idx

        if best_label == 0:
            return mask

        cleaned = np.zeros_like(mask)
        cleaned[labels == best_label] = 255
        return cleaned

    def _fallback_segment(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        gc_mask, distance_mask = self._build_grabcut_prior(image)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        try:
            cv2.grabCut(
                image,
                gc_mask,
                (1, 1, max(1, w - 2), max(1, h - 2)),
                bgd_model,
                fgd_model,
                7,
                cv2.GC_INIT_WITH_MASK,
            )
            garment_mask = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                255,
                0,
            ).astype(np.uint8)
        except cv2.error as exc:
            log(f"GrabCut fallback failed, using distance prior only: {exc}")
            garment_mask = distance_mask

        if np.count_nonzero(garment_mask) == 0:
            garment_mask = distance_mask

        garment_mask = self._select_primary_component(garment_mask)
        # Large closing and Gaussian thresholding enlarge sleeves, collars, and
        # hems.  Keep the GrabCut contour intact; only bridge one-pixel cracks.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        garment_mask = self._select_primary_component(garment_mask)
        return ((garment_mask > 0).astype(np.uint8) * 255)

    def _birefnet_segment(self, image: np.ndarray) -> np.ndarray:
        """Run BiRefNet at its native high-resolution inference size."""
        h, w = image.shape[:2]
        resized = resize_image(image, (1024, 1024))
        tensor = normalize_image(resized)
        tensor = (
            torch.from_numpy(tensor)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self.device)
        )
        with torch.inference_mode():
            output = self.model(tensor)

        if isinstance(output, dict):
            pred = output.get("logits")
            if pred is None:
                pred = next(reversed(output.values()))
        elif hasattr(output, "logits"):
            pred = output.logits
        else:
            pred = output[-1] if isinstance(output, (tuple, list)) else output
        while isinstance(pred, (tuple, list)):
            pred = pred[-1]
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
        pred = torch.nn.functional.interpolate(
            pred, size=(h, w), mode="bilinear", align_corners=False
        )
        alpha = torch.sigmoid(pred)[0, 0].float().cpu().numpy()
        del tensor, output, pred

        # A moderately permissive threshold preserves pale hems/sleeves against
        # white catalog backgrounds. Remove only tiny detached noise.
        mask = (alpha >= 0.35).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        mask = self._select_primary_component(mask)
        coverage = float(np.count_nonzero(mask)) / max(float(mask.size), 1.0)
        if not 0.01 <= coverage <= 0.92:
            raise RuntimeError(f"implausible BiRefNet coverage {coverage:.3f}")
        log(f"Using BiRefNet garment segmentation (coverage={coverage:.3f})")
        return mask

    def segment(self, image: np.ndarray) -> np.ndarray:
        if self.model is None and not self.use_fallback:
            self.load()
        if self.model is not None:
            try:
                return self._birefnet_segment(image)
            except Exception as exc:
                log(f"BiRefNet inference failed ({exc}); trying rembg")

        # rembg is substantially more reliable than a center-biased GrabCut
        # prior for catalog shots with long sleeves, pale cloth, or shadows.
        try:
            from PIL import Image as PILImage
            from rembg import remove

            removed = remove(PILImage.fromarray(image), only_mask=True)
            mask = np.array(removed.convert("L"))
            mask = ((mask > 127).astype(np.uint8) * 255)
            coverage = float(np.count_nonzero(mask)) / max(float(mask.size), 1.0)
            if 0.01 <= coverage <= 0.90:
                mask = self._select_primary_component(mask)
                mask = cv2.morphologyEx(
                    mask,
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                    iterations=1,
                )
                log(f"Using rembg garment segmentation (coverage={coverage:.3f})")
                return ((mask > 0).astype(np.uint8) * 255)
            log(f"rembg mask rejected (coverage={coverage:.3f}); using GrabCut")
        except Exception as exc:
            log(f"rembg unavailable/failed ({exc}); using GrabCut")

        log("Using fallback segmentation")
        return self._fallback_segment(image)

    def extract_garment(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        garment = image.copy()
        alpha = np.stack([mask] * 3, axis=-1) / 255.0
        return (garment * alpha).astype(np.uint8)

    def visualize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        save_path: Optional[str] = None,
    ) -> np.ndarray:
        overlay = image.copy()
        overlay[mask > 0] = [0, 255, 0]
        vis = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        extracted = self.extract_garment(image, mask)
        vis_combined = np.hstack([image, vis, extracted])
        if save_path:
            save_image(vis_combined, save_path)
        return vis_combined


class GarmentAttributeExtractor:
    """Extract garment attributes (category, sleeve, neck, length)."""

    def __init__(self, device: str = DEVICE):
        self.device = device
        self.model: Any | None = None
        self.processor: Any | None = None
        self.use_fallback = False
        self.model_name = GARMENT_MODELS["florence2"]["model_name"]

    def load(self) -> "GarmentAttributeExtractor":
        try:
            import transformers

            # Florence-2 is implemented as a custom causal-LM architecture.
            # Recent Transformers releases reject it through Vision2Seq, which
            # silently left the pipeline on shape-only classification.
            auto_model = getattr(transformers, "AutoModelForCausalLM", None)
            auto_processor = getattr(transformers, "AutoProcessor", None)
            if auto_model is None or auto_processor is None:
                raise ImportError("transformers Florence-2 auto-model support is unavailable")

            log("Loading Florence-2 (this may take a while)...")
            self.processor = auto_processor.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            loaded_model = auto_model.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self.model = loaded_model.to(self.device)
            if self.model is None:
                raise RuntimeError("Florence-2 model failed to load")
            self.model.eval()
            log("Florence-2 loaded successfully")
        except Exception as exc:
            log(f"Could not load Florence-2: {exc}")
            log("Will use rule-based attribute extraction")
            self.use_fallback = True
        return self

    def unload(self) -> None:
        self.model = None
        self.processor = None
        free_gpu_memory()

    def _default_attributes(self) -> Dict[str, Any]:
        return {
            "category": "unknown",
            "sleeve": "unknown",
            "neck": "unknown",
            "length": "unknown",
            "colors": [],
            "aspect_ratio": 0,
            "coverage": 0,
            "confidence": "none",
        }

    def _mask_bbox(self, mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    def _outer_band_depth(self, crop: np.ndarray, start: int, end: int) -> float:
        band = crop[:, start:end]
        if band.size == 0 or np.count_nonzero(band) == 0:
            return 0.0
        ys = np.where(np.any(band > 0, axis=1))[0]
        if len(ys) == 0:
            return 0.0
        return float(ys.max() + 1) / float(crop.shape[0])

    def _row_widths(self, crop: np.ndarray) -> np.ndarray:
        widths = np.count_nonzero(crop > 0, axis=1).astype(np.float32)
        return widths / max(float(crop.shape[1]), 1.0)

    def _top_edge_profile(self, crop: np.ndarray) -> np.ndarray:
        profile = np.full(crop.shape[1], crop.shape[0], dtype=np.int32)
        for x in range(crop.shape[1]):
            ys = np.where(crop[:, x] > 0)[0]
            if len(ys) > 0:
                profile[x] = int(ys[0])
        return profile

    def _extract_shape_features(self, mask: np.ndarray) -> Dict[str, float]:
        bbox = self._mask_bbox(mask)
        if bbox is None:
            return {}

        x1, y1, x2, y2 = bbox
        crop = (mask[y1 : y2 + 1, x1 : x2 + 1] > 0).astype(np.uint8) * 255
        bbox_h, bbox_w = crop.shape
        row_widths = self._row_widths(crop)
        upper_band = row_widths[max(0, bbox_h // 8) : max(1, bbox_h * 3 // 8)]
        mid_band = row_widths[max(0, bbox_h * 2 // 5) : max(1, bbox_h * 3 // 5)]
        lower_band = row_widths[max(0, bbox_h * 3 // 4) :]

        top_edge = self._top_edge_profile(crop)
        cx1 = bbox_w // 4
        cx2 = bbox_w - bbox_w // 4
        center_edge = top_edge[cx1:cx2] if cx2 > cx1 else top_edge
        finite_center = center_edge[center_edge < bbox_h]
        full_edge = top_edge[top_edge < bbox_h]
        neck_depth = 0.0
        if len(finite_center) > 0 and len(full_edge) > 0:
            neck_depth = float(np.max(finite_center) - np.min(full_edge)) / max(float(bbox_h), 1.0)

        side_band = max(3, int(round(bbox_w * 0.16)))
        left_depth = self._outer_band_depth(crop, 0, side_band)
        right_depth = self._outer_band_depth(crop, max(0, bbox_w - side_band), bbox_w)
        sleeve_reach = max(left_depth, right_depth)

        lower_center_gap = 0.0
        bottom_strip = crop[max(0, bbox_h * 4 // 5) :, bbox_w // 3 : bbox_w * 2 // 3]
        if bottom_strip.size > 0:
            lower_center_gap = 1.0 - (
                float(np.count_nonzero(bottom_strip > 0)) / float(bottom_strip.size)
            )

        mask_pixels = float(np.count_nonzero(mask > 0))
        bbox_area = float(max(1, bbox_w * bbox_h))
        fill_ratio = mask_pixels / bbox_area
        bottom_flare = float(np.median(lower_band) - np.median(mid_band)) if len(lower_band) and len(mid_band) else 0.0
        shoulder_flare = float(np.max(upper_band) - np.median(mid_band)) if len(upper_band) and len(mid_band) else 0.0

        return {
            "bbox_x1": float(x1),
            "bbox_y1": float(y1),
            "bbox_x2": float(x2),
            "bbox_y2": float(y2),
            "bbox_w": float(bbox_w),
            "bbox_h": float(bbox_h),
            "fill_ratio": float(fill_ratio),
            "height_ratio": float(bbox_h) / max(float(mask.shape[0]), 1.0),
            "width_ratio": float(bbox_w) / max(float(mask.shape[1]), 1.0),
            "aspect_ratio": float(bbox_w) / max(float(bbox_h), 1.0),
            "top_ratio": float(y1) / max(float(mask.shape[0]), 1.0),
            "bottom_ratio": float(y2 + 1) / max(float(mask.shape[0]), 1.0),
            "neck_depth": float(neck_depth),
            "sleeve_reach": float(sleeve_reach),
            "lower_center_gap": float(lower_center_gap),
            "bottom_flare": float(bottom_flare),
            "shoulder_flare": float(shoulder_flare),
        }

    def _detect_sleeves(self, features: Dict[str, float]) -> str:
        sleeve_reach = features.get("sleeve_reach", 0.0)
        # Sleeve reach is measured independently at both outer edges.  Shoulder
        # flare is not a reliable sleeve signal: a straight-cut cardigan or
        # sweatshirt has almost none, yet its sleeves can extend to the hem.
        if sleeve_reach < 0.14:
            return "sleeveless"
        # The measured reach includes the shoulder seam; on flat product shots
        # a conventional short sleeve commonly occupies 35–50% of the bbox.
        if sleeve_reach < 0.62:
            return "short"
        if sleeve_reach < 0.82:
            return "half"
        return "full"

    def _detect_neck(self, mask: np.ndarray, features: Dict[str, float]) -> str:
        bbox = self._mask_bbox(mask)
        if bbox is None:
            return "unknown"
        x1, y1, x2, y2 = bbox
        crop = (mask[y1 : y2 + 1, x1 : x2 + 1] > 0).astype(np.uint8) * 255
        ch, cw = crop.shape
        top_edge = self._top_edge_profile(crop)
        valid = top_edge[top_edge < ch]
        if len(valid) < max(8, cw // 6):
            return "unknown"

        center_start = cw // 3
        center_end = cw - cw // 3
        center_profile = top_edge[center_start:center_end]
        center_profile = center_profile[center_profile < ch]
        if len(center_profile) == 0:
            return "unknown"

        depth = features.get("neck_depth", 0.0)
        center_span = float(len(center_profile)) / max(float(cw), 1.0)

        # Stand-up / mock collar: garment mask rises above the shoulder line
        # (widest row in the upper third) by a clear vertical band.
        upper = crop[: max(1, ch // 3), :]
        row_widths = np.count_nonzero(upper, axis=1).astype(np.float32)
        if row_widths.max() > 0:
            shoulder_row = int(np.argmax(row_widths))
            collar_top = int(np.min(center_profile))
            rise = float(shoulder_row - collar_top) / max(float(ch), 1.0)
            # Closed high collar also has a relatively narrow top opening.
            top_band = crop[collar_top : collar_top + max(2, ch // 25), :]
            top_width = float(np.count_nonzero(top_band)) / max(
                float(top_band.size), 1.0
            )
            if rise >= 0.06 and top_width < 0.55:
                return "high"

        if depth > 0.17:
            return "v_neck"
        if depth < 0.05 and center_span < 0.22:
            return "collar"
        return "round"

    def _detect_category(self, features: Dict[str, float], sleeve: str, neck: str) -> str:
        height_ratio = features.get("height_ratio", 0.0)
        top_ratio = features.get("top_ratio", 0.0)
        bottom_ratio = features.get("bottom_ratio", 0.0)
        bottom_flare = features.get("bottom_flare", 0.0)
        lower_center_gap = features.get("lower_center_gap", 0.0)
        fill_ratio = features.get("fill_ratio", 0.0)
        shoulder_flare = features.get("shoulder_flare", 0.0)

        if lower_center_gap > 0.45 and bottom_ratio > 0.75:
            return "pants"
        if top_ratio > 0.14 and bottom_ratio > 0.72 and bottom_flare > 0.12:
            return "skirt"

        # A long product silhouette alone is not enough to call an upper-body
        # garment a dress.  Cardigans and long sweaters often fill most of a
        # square catalog image.  Require a dress-like flare or a leg split.
        if height_ratio > 0.78 and bottom_ratio > 0.88 and top_ratio < 0.12:
            if lower_center_gap > 0.28:
                return "jumpsuit"
            if bottom_flare > 0.16 and sleeve != "full":
                return "dress"

        if sleeve in {"short", "half"}:
            return "shirt" if neck == "collar" else "tshirt"

        if sleeve == "sleeveless":
            return "dress" if height_ratio > 0.8 and bottom_ratio > 0.9 else "top"

        if fill_ratio < 0.58 and neck == "collar":
            return "jacket" if shoulder_flare > 0.08 else "coat"
        if sleeve == "full":
            return "shirt" if neck == "collar" else "sweater"

        return "shirt" if neck == "collar" else "top"

    def _detect_length(self, features: Dict[str, float]) -> str:
        height_ratio = features.get("height_ratio", 0.0)
        if height_ratio < 0.35:
            return "crop"
        if height_ratio < 0.52:
            return "waist"
        if height_ratio < 0.72:
            return "hip"
        if height_ratio < 0.88:
            return "knee"
        return "full"

    def _extract_colors(self, image: np.ndarray, mask: np.ndarray) -> list[Dict[str, Any]]:
        pixels = image[mask > 0]
        if len(pixels) == 0:
            return []
        pixels = pixels.reshape(-1, 3).astype(np.float32)
        best_labels = np.zeros((pixels.shape[0], 1), dtype=np.int32)
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2,
        )
        _, labels, centers = cv2.kmeans(
            pixels, 3, best_labels, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        colors: list[Dict[str, Any]] = []
        for idx, center in enumerate(centers):
            count = int(np.sum(labels == idx))
            percentage = round(count / max(len(labels), 1) * 100, 1)
            rgb = [int(c) for c in center]
            colors.append(
                {
                    "rgb": rgb,
                    "hex": "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2]),
                    "percentage": percentage,
                }
            )
        colors.sort(key=lambda item: item["percentage"], reverse=True)
        return colors

    def _fallback_attributes(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        bbox = self._mask_bbox(mask)
        if bbox is None:
            return self._default_attributes()

        features = self._extract_shape_features(mask)
        sleeve_type = self._detect_sleeves(features)
        neck_type = self._detect_neck(mask, features)
        category = self._detect_category(features, sleeve_type, neck_type)
        length = self._detect_length(features)
        colors = self._extract_colors(image, mask)
        coverage = float(np.count_nonzero(mask > 0)) / float(mask.size)

        return {
            "category": category,
            "sleeve": sleeve_type,
            "neck": neck_type,
            "length": length,
            "colors": colors,
            "aspect_ratio": round(features.get("aspect_ratio", 0.0), 2),
            "coverage": round(coverage, 2),
            "mask_fill": round(features.get("fill_ratio", 0.0), 2),
            "confidence": "medium",
        }

    def extract(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        if self.model is None and not self.use_fallback:
            self.load()
        if self.use_fallback or self.model is None or self.processor is None:
            log("Using rule-based attribute extraction")
            return self._fallback_attributes(image, mask)

        try:
            from PIL import Image as PILImage

            caption_image = np.full_like(image, 128)
            caption_image[mask > 0] = image[mask > 0]
            pil_image = PILImage.fromarray(caption_image)
            prompt = "<DETAILED_CAPTION>"
            inputs = self.processor(
                text=prompt, images=pil_image, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=1024,
                    num_beams=3,
                )
            generated_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]
            parsed_answer = self.processor.post_process_generation(
                generated_text,
                task="<DETAILED_CAPTION>",
                image_size=(image.shape[1], image.shape[0]),
            )
            caption = parsed_answer.get("<DETAILED_CAPTION>", "")
            attributes = self._parse_caption(caption)
            attributes["caption"] = caption
            attributes["confidence"] = "high"
            shape_attrs = self._fallback_attributes(image, mask)
            # Florence often omits sleeve words ("bomber jacket") — fill from shape.
            if attributes.get("sleeve") in {None, "", "unknown"}:
                attributes["sleeve"] = shape_attrs.get("sleeve", "unknown")
                attributes["sleeve_source"] = "shape_fallback"
            attributes = self._apply_category_sleeve_priors(attributes, caption)
            attributes = self._reconcile_neck_with_geometry(
                attributes, shape_attrs, caption
            )
            if attributes.get("length") in {None, "", "unknown"}:
                attributes["length"] = shape_attrs.get("length", "unknown")
            return attributes
        except Exception as exc:
            log(f"Florence-2 inference failed: {exc}")
            return self._fallback_attributes(image, mask)

    def _reconcile_neck_with_geometry(
        self,
        attributes: Dict[str, Any],
        shape_attrs: Dict[str, Any],
        caption: str = "",
    ) -> Dict[str, Any]:
        """Follow the PRODUCT garment neck — never invent a collar.

        Priority:
          1) Explicit neck words in caption (stand-up / v-neck / crew …)
          2) Geometry from the garment mask silhouette
          3) Florence neck if already set
          4) Default round (NOT high) when still unknown

        Category alone (jacket/puffer) must NOT force a high collar — that
        was overwriting true round-neck products.
        """
        neck = (attributes.get("neck") or "unknown").lower()
        geo_neck = (shape_attrs.get("neck") or "unknown").lower()
        text = f"{caption}".lower()

        explicit_high = (
            "stand-up collar", "standup collar", "stand up collar",
            "standing collar", "mock neck", "mock-neck", "funnel neck",
            "turtleneck", "turtle neck", "high neck", "high-neck",
        )
        explicit_open = (
            "crew neck", "crewneck", "round neck", "v-neck", "v neck",
            "scoop neck", "boat neck", "deep neck",
        )

        if any(c in text for c in explicit_high):
            attributes["neck"] = "high"
            attributes["neck_source"] = "caption_explicit"
        elif any(c in text for c in explicit_open):
            if "v-neck" in text or "v neck" in text:
                attributes["neck"] = "v_neck"
            elif "scoop" in text:
                attributes["neck"] = "scoop"
            elif "boat" in text:
                attributes["neck"] = "boat"
            else:
                attributes["neck"] = "round"
            attributes["neck_source"] = "caption_explicit"
        elif neck in {"round", "v_neck", "scoop", "boat"}:
            # Trust Florence/open detection — do not let geometry invent a collar.
            attributes["neck_source"] = attributes.get("neck_source") or "florence"
        elif geo_neck not in {"", "unknown", "none"}:
            attributes["neck"] = geo_neck
            attributes["neck_source"] = "geometry"
        elif neck in {"", "unknown", "none"}:
            attributes["neck"] = "round"
            attributes["neck_source"] = "default_round"
        # else: keep Florence neck as-is
        return attributes

    def _apply_category_sleeve_priors(self, attributes: Dict[str, Any], caption: str = "") -> Dict[str, Any]:
        """Bomber/varsity/hoodie/coat → full sleeve when caption doesn't say short."""
        cat = (attributes.get("category") or "").lower()
        sleeve = (attributes.get("sleeve") or "unknown").lower()
        text = f"{caption} {cat}".lower()
        short_cues = ("short sleeve", "sleeveless", "tank", "cap sleeve", "half sleeve")
        full_cues = (
            "bomber", "varsity", "hoodie", "sweatshirt", "puffer", "parka",
            "windbreaker", "trench", "blazer", "overcoat", "long sleeve", "full sleeve",
        )
        if any(c in text for c in short_cues):
            if "sleeveless" in text or "tank" in text:
                attributes["sleeve"] = "sleeveless"
            elif "half" in text:
                attributes["sleeve"] = "half"
            else:
                attributes["sleeve"] = "short"
            return attributes
        if cat in {"jacket", "coat", "hoodie", "sweater"} or any(c in text for c in full_cues):
            if sleeve in {"", "unknown", "none"}:
                attributes["sleeve"] = "full"
                attributes["sleeve_source"] = attributes.get("sleeve_source") or "category_prior"
        return attributes

    def _parse_caption(self, caption: str) -> Dict[str, Any]:
        caption_lower = caption.lower()

        category = "unknown"
        # Specific outerwear terms must win over generic words such as "shirt"
        # that Florence may also include in a detailed caption.
        category_aliases = {
            "windbreaker": "jacket",
            "bomber": "jacket",
            "varsity": "jacket",
            "blazer": "jacket",
            "hoodie": "hoodie",
            "sweatshirt": "sweater",
            "sweater": "sweater",
            "jacket": "jacket",
            "overcoat": "coat",
            "coat": "coat",
            "t-shirt": "tshirt",
            "tee shirt": "tshirt",
            "tee": "tshirt",
            "shirt": "shirt",
            "top": "top",
            "blouse": "blouse",
            "dress": "dress",
            "gown": "dress",
            "pants": "pants",
            "trousers": "trousers",
            "jeans": "jeans",
            "shorts": "shorts",
            "skirt": "skirt",
            "jumpsuit": "jumpsuit",
        }
        for alias, normalized in category_aliases.items():
            if alias in caption_lower:
                category = normalized
                break
        if category == "unknown":
            for cat in GARMENT_CATEGORIES:
                if cat in caption_lower:
                    category = cat
                    break

        sleeve = "unknown"
        sleeve_aliases = {
            "sleeveless": "sleeveless",
            "cap sleeve": "short",
            "short sleeve": "short",
            "short-sleeve": "short",
            "short sleeved": "short",
            "half sleeve": "half",
            "half-sleeve": "half",
            "three quarter": "three_quarter",
            "three-quarter": "three_quarter",
            "full sleeve": "full",
            "long sleeve": "full",
            "long-sleeve": "full",
            "long sleeved": "full",
            "bomber": "full",
            "varsity": "full",
            "hoodie": "full",
            "puffer": "full",
            "parka": "full",
            "blazer": "full",
            "windbreaker": "full",
        }
        for alias, normalized in sleeve_aliases.items():
            if alias in caption_lower:
                sleeve = normalized
                break
        if sleeve == "unknown":
            for sleeve_name in SLEEVE_TYPES:
                if sleeve_name in caption_lower or sleeve_name.replace("_", " ") in caption_lower:
                    sleeve = sleeve_name
                    break

        neck = "unknown"
        # Order matters: more specific high-collar cues before generic "collar"/"round".
        neck_aliases = {
            "stand-up collar": "high",
            "standup collar": "high",
            "stand up collar": "high",
            "standing collar": "high",
            "ribbed collar": "high",
            "mock neck": "high",
            "mock-neck": "high",
            "funnel neck": "high",
            "high neck": "high",
            "high-neck": "high",
            "turtleneck": "turtle",
            "turtle neck": "turtle",
            # Do NOT map category words (puffer/bomber/hoodie) → high neck.
            # That forced collars onto round-neck products.
            "crew neck": "round",
            "round neck": "round",
            "crewneck": "round",
            "ringer collar": "round",
            "ringer neck": "round",
            "v-neck": "v_neck",
            "v neck": "v_neck",
            "collared": "collar",
            "lapel": "collar",
            "shirt collar": "collar",
            "collar": "collar",
            "scoop neck": "scoop",
            "boat neck": "boat",
            "halter": "halter",
        }
        for alias, normalized in neck_aliases.items():
            if alias in caption_lower:
                neck = normalized
                break
        if neck == "unknown":
            for neck_name in NECK_TYPES:
                if neck_name in caption_lower or neck_name.replace("_", " ") in caption_lower:
                    neck = neck_name
                    break

        length = "unknown"
        length_text = re.sub(
            r"\b(?:short|long|full|half|three[- ]quarter)\s*[- ]?(?:sleeves?|sleeved)\b",
            "",
            caption_lower,
        )
        length_keywords = {
            "cropped": "crop",
            "crop": "crop",
            "waist": "waist",
            "hip": "hip",
            "knee": "knee",
            "full": "full",
            "long": "full",
            "short": "short",
        }
        for keyword, normalized in length_keywords.items():
            if keyword in length_text:
                length = normalized
                break

        return {
            "category": category,
            "sleeve": sleeve,
            "neck": neck,
            "length": length,
            "colors": [],
            "aspect_ratio": 0,
            "coverage": 0,
        }


class GarmentExtractor:
    """Main class for Stage 2: Garment image understanding."""

    def __init__(self, device: str = DEVICE):
        self.device = device
        self.segmenter = GarmentSegmenter(device)
        self.attribute_extractor = GarmentAttributeExtractor(device)
        self.loaded_modules: list[str] = []

    def load_all(self) -> "GarmentExtractor":
        log("=" * 60)
        log("Loading Garment Extractor Models...")
        log("=" * 60)
        self.segmenter.load()
        self.attribute_extractor.load()
        self.loaded_modules = ["segmenter", "attributes"]
        log("All garment extractor models loaded!")
        print_gpu_status()
        return self

    def unload_all(self) -> None:
        log("Unloading garment extractor models...")
        self.segmenter.unload()
        self.attribute_extractor.unload()
        self.loaded_modules = []
        log("All models unloaded")
        print_gpu_status()

    @staticmethod
    def _load_letterboxed(image_path: str) -> np.ndarray:
        """Load the garment preserving aspect ratio (letterbox, no stretch).

        Plain resize to GARMENT_IMAGE_SIZE distorts prints/logos and shifts
        their apparent position. Padding uses the median border color so pale
        garments on white backgrounds keep a coherent background for
        segmentation.
        """
        img = load_image(image_path)
        target_w, target_h = GARMENT_IMAGE_SIZE
        h, w = img.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        border = np.concatenate(
            [
                img[0, :, :], img[-1, :, :],
                img[:, 0, :], img[:, -1, :],
            ],
            axis=0,
        )
        pad_color = np.median(border, axis=0).astype(np.uint8)
        canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
        y0 = (target_h - new_h) // 2
        x0 = (target_w - new_w) // 2
        canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
        return canvas

    def extract(self, image_path: str, use_cache: bool = True) -> Dict[str, Any]:
        log("\n" + "=" * 60)
        log("STAGE 2: Garment Extraction")
        log("=" * 60)
        log(f"Image: {image_path}")
        image = self._load_letterboxed(image_path)
        img_hash = get_image_hash(image)
        cache_key = f"garment_{GARMENT_CACHE_VERSION}_{img_hash}"
        if use_cache:
            cached = load_from_cache(cache_key)
            if cached is not None:
                log("Using cached garment extraction")
                mask = cached["mask"]
                garment_only = cached.get("garment_only")
                if garment_only is None:
                    garment_only = self.segmenter.extract_garment(image, mask)
                attributes = cached["attributes"]
                if isinstance(attributes, np.ndarray) and attributes.dtype == object:
                    attributes = attributes.item()
                return {
                    "image": image,
                    "image_path": image_path,
                    "image_size": image.shape[:2],
                    "mask": mask,
                    "garment_only": garment_only,
                    "attributes": attributes,
                }

        self.load_all()
        results: Dict[str, Any] = {
            "image": image,
            "image_path": image_path,
            "image_size": image.shape[:2],
        }

        log("\n[1/2] Running Garment Segmentation...")
        mask = self.segmenter.segment(image)
        results["mask"] = mask
        results["garment_only"] = self.segmenter.extract_garment(image, mask)
        log(f"  Segmentation complete. Coverage: {np.sum(mask > 0) / mask.size * 100:.1f}%")

        log("\n[2/2] Running Attribute Extraction...")
        attributes = self.attribute_extractor.extract(image, mask)
        results["attributes"] = attributes
        log("  Attributes detected:")
        log(f"    Category: {attributes['category']}")
        log(f"    Sleeve: {attributes['sleeve']}")
        log(f"    Neck: {attributes['neck']}")
        log(f"    Length: {attributes['length']}")
        if attributes.get("colors"):
            log(f"    Colors: {len(attributes['colors'])} dominant colors")

        if use_cache:
            cache_data = {
                "mask": mask,
                "garment_only": results["garment_only"],
                "attributes": np.array(attributes, dtype=object),
            }
            save_to_cache(cache_key, cache_data)

        log("\n" + "=" * 60)
        log("Garment Extraction Complete!")
        log("=" * 60)
        print_gpu_status()
        return results

    def visualize_all(self, results: Dict[str, Any], output_dir: str) -> None:
        ensure_dir(output_dir)
        image = results["image"]
        mask = results["mask"]
        self.segmenter.visualize(
            image, mask, save_path=os.path.join(output_dir, "01_segmentation.png")
        )
        attr = results["attributes"]
        vis = image.copy()
        y_offset = 30
        info_lines = [
            f"Category: {attr['category']}",
            f"Sleeve: {attr['sleeve']}",
            f"Neck: {attr['neck']}",
            f"Length: {attr['length']}",
            f"Confidence: {attr.get('confidence', 'N/A')}",
        ]
        for line in info_lines:
            cv2.putText(
                vis,
                line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            y_offset += 30
        if attr.get("colors"):
            x_offset = 10
            for color_info in attr["colors"][:5]:
                rgb = color_info["rgb"]
                cv2.rectangle(
                    vis,
                    (x_offset, y_offset),
                    (x_offset + 30, y_offset + 20),
                    rgb[::-1],
                    -1,
                )
                cv2.putText(
                    vis,
                    f"{color_info['percentage']}%",
                    (x_offset + 35, y_offset + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                )
                x_offset += 80
        save_image(vis, os.path.join(output_dir, "02_attributes.png"))
        garment_rgba = np.dstack([results["garment_only"], mask])
        save_image(garment_rgba, os.path.join(output_dir, "03_garment_rgba.png"))
        log(f"All visualizations saved to {output_dir}")
