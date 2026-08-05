"""Stage 4: Pixel-precise mask refinement (SAM2 + GrabCut + filters)."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import PipelineConfig
from ..pose.pose_estimator import PoseResult


class MaskRefiner:
    """Surgical local refinement of error regions."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.device = self._resolve_device(self.config.device)
        self._sam_predictor = None
        self._sam_available = False
        if self.config.enable_sam2:
            self._try_load_sam2()

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        if device:
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _try_load_sam2(self) -> None:
        """Load SAM 2 via transformers if available; otherwise mark unavailable."""
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor

            model_id = self.config.sam2_model
            self._sam_processor = Sam2Processor.from_pretrained(model_id)
            self._sam_model = Sam2Model.from_pretrained(model_id).to(self.device)
            self._sam_model.eval()
            self._sam_available = True
            self._sam_backend = "transformers"
            print(f"[refine] SAM2 loaded: {model_id}")
        except Exception as exc:
            # Fallback attempt: segment-anything-2 package style
            try:
                self._try_load_sam2_native()
            except Exception as exc2:
                print(f"[refine] SAM2 unavailable ({exc}); native fallback failed ({exc2})")
                self._sam_available = False

    def _try_load_sam2_native(self) -> None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        # Expect checkpoint/config to be resolvable from HF cache or local paths
        ckpt = "sam2_hiera_large.pt"
        cfg = "sam2_hiera_l.yaml"
        self._sam_predictor = SAM2ImagePredictor(build_sam2(cfg, ckpt))
        self._sam_available = True
        self._sam_backend = "native"
        print("[refine] SAM2 loaded via native sam2 package")

    def refine(
        self,
        image_bgr: np.ndarray,
        initial_mask: np.ndarray,
        error_regions: np.ndarray,
        pose: Optional[PoseResult] = None,
        use_box_prompts: bool = False,
    ) -> np.ndarray:
        mask = (initial_mask > 0).astype(np.uint8)
        errors = (error_regions > 0).astype(np.uint8)

        if errors.max() == 0:
            return self._postprocess(image_bgr, mask)

        if self._sam_available:
            mask = self._refine_with_sam2(image_bgr, mask, errors, use_box_prompts)

        if self.config.enable_grabcut:
            mask = self._grabcut_local(image_bgr, mask, errors)

        if self.config.enable_guided_filter:
            mask = self._edge_aware_refinement(image_bgr, mask)

        severity = float(errors.mean())
        mask = self._morphological_cleanup(mask, severity)
        return mask

    def _refine_with_sam2(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        error_regions: np.ndarray,
        use_box_prompts: bool,
    ) -> np.ndarray:
        if getattr(self, "_sam_backend", None) == "transformers":
            return self._refine_sam2_transformers(
                image_bgr, mask, error_regions, use_box_prompts
            )
        return self._refine_sam2_native(image_bgr, mask, error_regions, use_box_prompts)

    def _refine_sam2_native(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        error_regions: np.ndarray,
        use_box_prompts: bool,
    ) -> np.ndarray:
        refined = mask.copy()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self._sam_predictor.set_image(rgb)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            error_regions, connectivity=8
        )
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 20:
                continue
            cx, cy = int(centroids[i][0]), int(centroids[i][1])
            is_fp = mask[cy, cx] > 0  # leakage (false positive)

            if use_box_prompts:
                x, y, bw, bh = (
                    stats[i, cv2.CC_STAT_LEFT],
                    stats[i, cv2.CC_STAT_TOP],
                    stats[i, cv2.CC_STAT_WIDTH],
                    stats[i, cv2.CC_STAT_HEIGHT],
                )
                pad = 8
                box = np.array(
                    [x - pad, y - pad, x + bw + pad, y + bh + pad], dtype=np.float32
                )
                masks, scores, _ = self._sam_predictor.predict(
                    box=box[None, :],
                    multimask_output=True,
                )
            else:
                point_coords = np.array([[cx, cy]], dtype=np.float32)
                point_labels = np.array([0 if is_fp else 1], dtype=np.int32)
                # Distance-guided confident FG point when fixing holes
                if not is_fp:
                    conf_pt = self._distance_guided_point(mask, labels == i)
                    if conf_pt is not None:
                        point_coords = np.vstack([point_coords, conf_pt])
                        point_labels = np.append(point_labels, 1)

                masks, scores, _ = self._sam_predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )

            best = masks[int(np.argmax(scores))].astype(np.uint8)
            region = labels == i
            if is_fp:
                refined[region] = 0
                # keep pixels SAM still thinks are FG inside the error blob
                refined[region & (best > 0)] = 1
            else:
                refined[region & (best > 0)] = 1
                # also allow small expansion from SAM inside dilated error
                dil = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                refined[dil & (best > 0)] = 1

        return refined

    def _refine_sam2_transformers(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        error_regions: np.ndarray,
        use_box_prompts: bool,
    ) -> np.ndarray:
        """Transformers SAM2 API varies by version; apply best-effort prompts."""
        import torch
        from PIL import Image

        refined = mask.copy()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            error_regions, connectivity=8
        )

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 20:
                continue
            cx, cy = int(centroids[i][0]), int(centroids[i][1])
            is_fp = mask[cy, cx] > 0

            x, y, bw, bh = (
                stats[i, cv2.CC_STAT_LEFT],
                stats[i, cv2.CC_STAT_TOP],
                stats[i, cv2.CC_STAT_WIDTH],
                stats[i, cv2.CC_STAT_HEIGHT],
            )
            pad = 12
            box = [x - pad, y - pad, x + bw + pad, y + bh + pad]

            try:
                if use_box_prompts:
                    inputs = self._sam_processor(
                        images=pil,
                        input_boxes=[[[box]]],
                        return_tensors="pt",
                    )
                else:
                    label = 0 if is_fp else 1
                    inputs = self._sam_processor(
                        images=pil,
                        input_points=[[[[cx, cy]]]],
                        input_labels=[[[label]]],
                        return_tensors="pt",
                    )
                inputs = {
                    k: (v.to(self.device) if hasattr(v, "to") else v)
                    for k, v in inputs.items()
                }
                with torch.inference_mode():
                    outputs = self._sam_model(**inputs)

                # Try common output attribute names across transformers versions
                low_res = None
                for attr in ("pred_masks", "masks", "iou_scores"):
                    if hasattr(outputs, "pred_masks"):
                        low_res = outputs.pred_masks
                        break
                if low_res is None:
                    continue

                # post-process if available
                if hasattr(self._sam_processor, "post_process_masks"):
                    processed = self._sam_processor.post_process_masks(
                        low_res.cpu(),
                        inputs["original_sizes"].cpu()
                        if "original_sizes" in inputs
                        else [(pil.size[1], pil.size[0])],
                        inputs["reshaped_input_sizes"].cpu()
                        if "reshaped_input_sizes" in inputs
                        else [(pil.size[1], pil.size[0])],
                    )
                    best = processed[0][0][0].numpy().astype(np.uint8)
                else:
                    m = low_res[0, 0]
                    if m.ndim == 3:
                        m = m[0]
                    best = (
                        torch.nn.functional.interpolate(
                            m.unsqueeze(0).unsqueeze(0).float(),
                            size=mask.shape,
                            mode="bilinear",
                            align_corners=False,
                        )
                        .squeeze()
                        .cpu()
                        .numpy()
                        > 0.0
                    ).astype(np.uint8)

                region = labels == i
                if is_fp:
                    refined[region] = 0
                    refined[region & (best > 0)] = 1
                else:
                    dil = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    refined[dil & (best > 0)] = 1
            except Exception as exc:
                # Fall back to morphological surgery for this component
                print(f"[refine] SAM2 component {i} failed: {exc}")
                region = labels == i
                if is_fp:
                    refined[region] = 0
                else:
                    refined[region] = 1

        return refined

    @staticmethod
    def _distance_guided_point(
        mask: np.ndarray, region: np.ndarray
    ) -> Optional[np.ndarray]:
        """Foreground point farthest from background (most confident interior)."""
        fg = ((mask > 0) & region).astype(np.uint8)
        if fg.max() == 0:
            # If hole region, pick center of region as FG seed after dilation into nearby FG
            ys, xs = np.where(region)
            if len(xs) == 0:
                return None
            return np.array([[xs.mean(), ys.mean()]], dtype=np.float32)

        dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return np.array([[cx, cy]], dtype=np.float32)

    def _grabcut_local(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        error_regions: np.ndarray,
    ) -> np.ndarray:
        refined = mask.copy()
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            error_regions, connectivity=8
        )
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 40:
                continue
            x, y, bw, bh = (
                stats[i, cv2.CC_STAT_LEFT],
                stats[i, cv2.CC_STAT_TOP],
                stats[i, cv2.CC_STAT_WIDTH],
                stats[i, cv2.CC_STAT_HEIGHT],
            )
            pad = 20
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2 = min(image_bgr.shape[1], x + bw + pad)
            y2 = min(image_bgr.shape[0], y + bh + pad)
            roi = image_bgr[y1:y2, x1:x2]
            roi_mask = refined[y1:y2, x1:x2].copy()
            if roi.size == 0:
                continue

            gc_mask = np.where(roi_mask == 0, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(
                np.uint8
            )
            # Sure labels from eroded/dilated mask
            sure_fg = cv2.erode(roi_mask, np.ones((3, 3), np.uint8))
            sure_bg = (cv2.dilate(roi_mask, np.ones((7, 7), np.uint8)) == 0).astype(
                np.uint8
            )
            gc_mask[sure_fg > 0] = cv2.GC_FGD
            gc_mask[sure_bg > 0] = cv2.GC_BGD

            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    roi, gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK
                )
            except Exception:
                continue
            cut = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0
            ).astype(np.uint8)
            # Only write back inside the padded error neighborhood
            local_err = labels[y1:y2, x1:x2] == i
            local_err = cv2.dilate(local_err.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            refined[y1:y2, x1:x2][local_err] = cut[local_err]
        return refined

    def _edge_aware_refinement(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask_f = mask.astype(np.float32)
        try:
            guided = cv2.ximgproc.guidedFilter(image_bgr, mask_f, radius=8, eps=1e-2)
            return (guided > 0.5).astype(np.uint8)
        except Exception:
            # Fallback: bilateral-ish blur via joint bilateral approximation
            blur = cv2.bilateralFilter(mask_f, d=7, sigmaColor=0.1, sigmaSpace=5)
            return (blur > 0.5).astype(np.uint8)

    @staticmethod
    def _morphological_cleanup(mask: np.ndarray, leakage_severity: float) -> np.ndarray:
        k = max(3, int(leakage_severity * 10))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        return cleaned

    def _postprocess(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = mask
        if self.config.enable_guided_filter:
            out = self._edge_aware_refinement(image_bgr, out)
        out = self._morphological_cleanup(out, 0.2)
        return out
