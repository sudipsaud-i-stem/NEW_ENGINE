"""SAM 2 executor: applies Florence target regions as precise add-only edits."""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np


class SAM2VTONExecutor:
    """
    Executor role: Florence targets → SAM 2 pixel-exact additions.
    Never edits protected pixels. Conservative score gate.
    """

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-large",
        device: Optional[str] = None,
        min_score: float = 0.75,
    ):
        self.model_id = model_id
        self.device = device or self._auto_device()
        self.min_score = min_score
        self._processor = None
        self._model = None
        self._predictor = None
        self.backend = "none"
        self._loaded = False

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def load(self) -> bool:
        if self._loaded:
            return True

        # Prefer transformers SAM2 (needs transformers>=4.51)
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor

            print(f"[sam2] Loading {self.model_id} on {self.device}...")
            self._processor = Sam2Processor.from_pretrained(self.model_id)
            self._model = Sam2Model.from_pretrained(self.model_id).to(self.device)
            self._model.eval()
            self.backend = "transformers"
            self._loaded = True
            return True
        except Exception as exc:
            print(f"[sam2] transformers Sam2 unavailable ({exc})")

        # SAM vit-base works on transformers 4.49 (Florence-compatible pin)
        try:
            from transformers import SamModel, SamProcessor

            model_id = "facebook/sam-vit-base"
            print(f"[sam2] Loading SAM fallback {model_id} on {self.device}...")
            self._processor = SamProcessor.from_pretrained(model_id)
            self._model = SamModel.from_pretrained(model_id).to(self.device)
            self._model.eval()
            self.backend = "transformers-sam"
            self._loaded = True
            return True
        except Exception as exc:
            print(f"[sam2] SAM vit-base failed: {exc}")

        # Native sam2 package
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._predictor = SAM2ImagePredictor(
                build_sam2("sam2_hiera_l.yaml", "sam2_hiera_large.pt")
            )
            self.backend = "native"
            self._loaded = True
            print("[sam2] Loaded native SAM2")
            return True
        except Exception as exc2:
            print(f"[sam2] Unavailable ({exc2}); will use GrabCut fallback only")
            self.backend = "none"
            self._loaded = False
            return False

    def unload(self) -> None:
        for attr in ("_model", "_processor", "_predictor"):
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)
        self._loaded = False
        self.backend = "none"
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[sam2] Unloaded")

    def execute_additions(
        self,
        image_bgr: np.ndarray,
        current_mask: np.ndarray,
        florence_tasks: List[dict],
        protected_mask: np.ndarray,
    ) -> np.ndarray:
        refined = (current_mask > 0).astype(np.uint8)
        protect = (protected_mask > 0).astype(np.uint8)

        if not florence_tasks:
            return refined

        if not self.load():
            return self._grabcut_targets(image_bgr, refined, florence_tasks, protect)

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if self.backend == "native" and self._predictor is not None:
            self._predictor.set_image(rgb)

        for task in florence_tasks:
            if task.get("type") not in ("structural", "leakage_fix", "neckline"):
                continue
            target = task.get("target_mask")
            if target is None:
                continue
            target = (target > 0).astype(np.uint8)
            if target.shape[:2] != refined.shape[:2]:
                target = cv2.resize(
                    target, (refined.shape[1], refined.shape[0]), interpolation=cv2.INTER_NEAREST
                )

            missing = ((target > 0) & (refined == 0) & (protect == 0)).astype(np.uint8)
            if not np.any(missing) or int(missing.sum()) < 3:
                continue

            best = self._predict_mask(rgb, missing, refined)
            if best is None:
                # GrabCut fallback for this task
                best = self._grabcut_single(image_bgr, missing, refined, protect)
                if best is None:
                    continue

            valid = ((best > 0) & (target > 0) & (protect == 0)).astype(np.uint8)
            # Add-only union
            refined = np.maximum(refined, valid)

        refined[protect > 0] = 0
        return refined

    def _predict_mask(
        self,
        rgb: np.ndarray,
        missing: np.ndarray,
        current: np.ndarray,
    ) -> Optional[np.ndarray]:
        ys, xs = np.where(missing > 0)
        if len(xs) < 3:
            return None

        # Stratified sample of FG points in missing region
        n = min(5, len(xs))
        indices = np.linspace(0, len(xs) - 1, n).astype(int)
        point_coords = np.stack([xs[indices], ys[indices]], axis=1).astype(np.float32)
        point_labels = np.ones(n, dtype=np.int32)

        # One confident BG point outside garment
        bg = (current == 0) & (missing == 0)
        bys, bxs = np.where(bg)
        if len(bxs) > 0:
            # farthest-ish from missing centroid
            cx, cy = float(xs.mean()), float(ys.mean())
            d = (bxs - cx) ** 2 + (bys - cy) ** 2
            bi = int(np.argmax(d))
            point_coords = np.vstack([point_coords, [[bxs[bi], bys[bi]]]])
            point_labels = np.append(point_labels, 0)

        if self.backend == "native" and self._predictor is not None:
            try:
                masks, scores, _ = self._predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )
                best_idx = int(np.argmax(scores))
                if float(scores[best_idx]) < self.min_score:
                    return None
                return masks[best_idx].astype(np.uint8)
            except Exception as exc:
                print(f"[sam2] native predict failed: {exc}")
                return None

        if self.backend in ("transformers", "transformers-sam"):
            return self._predict_transformers(rgb, point_coords, point_labels, missing.shape)

        return None

    def _predict_transformers(
        self,
        rgb: np.ndarray,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        out_shape,
    ) -> Optional[np.ndarray]:
        import torch
        from PIL import Image

        try:
            pil = Image.fromarray(rgb)
            pts = [[[float(x), float(y)] for x, y in point_coords]]
            labs = [[[int(v) for v in point_labels]]]
            inputs = self._processor(
                images=pil,
                input_points=pts,
                input_labels=labs,
                return_tensors="pt",
            )
            inputs = {
                k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()
            }
            with torch.inference_mode():
                outputs = self._model(**inputs)

            if not hasattr(outputs, "pred_masks"):
                return None

            if hasattr(self._processor, "post_process_masks"):
                processed = self._processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs.get("original_sizes", torch.tensor([[out_shape[0], out_shape[1]]])),
                    inputs.get(
                        "reshaped_input_sizes",
                        torch.tensor([[out_shape[0], out_shape[1]]]),
                    ),
                )
                # pick highest-score if available
                masks = processed[0][0]
                if hasattr(outputs, "iou_scores"):
                    scores = outputs.iou_scores[0][0].detach().cpu().numpy()
                    idx = int(np.argmax(scores))
                    if float(scores[idx]) < self.min_score:
                        return None
                    m = masks[idx].numpy().astype(np.uint8)
                else:
                    m = masks[0].numpy().astype(np.uint8)
                if m.shape[:2] != out_shape:
                    m = cv2.resize(m, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_NEAREST)
                return m

            low = outputs.pred_masks[0, 0]
            if low.ndim == 3:
                low = low[0]
            m = (
                torch.nn.functional.interpolate(
                    low.unsqueeze(0).unsqueeze(0).float(),
                    size=out_shape,
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze()
                .cpu()
                .numpy()
                > 0.0
            )
            return m.astype(np.uint8)
        except Exception as exc:
            print(f"[sam2] transformers predict failed: {exc}")
            return None

    def smooth_boundary(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        protected_mask: np.ndarray,
        add_only: bool = True,
    ) -> np.ndarray:
        base = (mask > 0).astype(np.uint8)
        protect = (protected_mask > 0).astype(np.uint8)
        try:
            guided = cv2.ximgproc.guidedFilter(
                image_bgr, base.astype(np.float32), radius=6, eps=0.02
            )
            soft = (guided > 0.5).astype(np.uint8)
            out = np.maximum(base, soft) if add_only else soft
        except Exception:
            out = base
        out[protect > 0] = 0
        return out

    def _grabcut_targets(
        self,
        image_bgr: np.ndarray,
        current: np.ndarray,
        tasks: List[dict],
        protect: np.ndarray,
    ) -> np.ndarray:
        refined = current.copy()
        for task in tasks:
            target = task.get("target_mask")
            if target is None:
                continue
            m = self._grabcut_single(image_bgr, target, refined, protect)
            if m is not None:
                refined = np.maximum(refined, m)
        refined[protect > 0] = 0
        return refined

    @staticmethod
    def _grabcut_single(
        image_bgr: np.ndarray,
        target: np.ndarray,
        current: np.ndarray,
        protect: np.ndarray,
    ) -> Optional[np.ndarray]:
        region = ((target > 0) & (protect == 0)).astype(np.uint8)
        if not np.any(region):
            return None
        ys, xs = np.where(region > 0)
        x1, x2 = max(0, int(xs.min()) - 8), min(image_bgr.shape[1], int(xs.max()) + 8)
        y1, y2 = max(0, int(ys.min()) - 8), min(image_bgr.shape[0], int(ys.max()) + 8)
        roi = image_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        local = current[y1:y2, x1:x2].copy()
        local_t = region[y1:y2, x1:x2]
        gc = np.where(local > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        gc[local_t > 0] = cv2.GC_FGD
        sure_bg = (cv2.dilate(local, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        gc[sure_bg > 0] = cv2.GC_BGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        except Exception:
            # Last resort: just add the target region
            out = np.zeros_like(current)
            out[region > 0] = 1
            return out

        cut = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        out = np.zeros_like(current)
        out[y1:y2, x1:x2] = cut
        out = ((out > 0) & (region > 0) & (protect == 0)).astype(np.uint8)
        return out
