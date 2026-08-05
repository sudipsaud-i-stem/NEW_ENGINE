"""Stage 0: Person-first extraction (BiRefNet primary, SAM2 / GrabCut fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class PersonExtraction:
    person_rgba: np.ndarray  # BGRA uint8
    person_bgr: np.ndarray  # person on white bg
    alpha_matte: np.ndarray  # float32 [0,1]
    person_mask: np.ndarray  # uint8 {0,1}
    full_original: np.ndarray  # original BGR
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[int, int]
    backend: str = "none"


class PersonExtractor:
    """
    Extract person before any VTON processing.

    Primary: BiRefNet (ZhengPeng7/BiRefNet)
    Fallback: SAM2 center prompt (if available) → GrabCut center box
    """

    def __init__(
        self,
        device: Optional[str] = None,
        use_birefnet: bool = True,
        birefnet_model: str = "ZhengPeng7/BiRefNet",
    ):
        self.device = device or self._auto_device()
        self.use_birefnet = use_birefnet
        self.birefnet_model_id = birefnet_model
        self._birefnet = None
        self._sam_processor = None
        self._sam_model = None
        self.backend = "none"

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def extract(self, image_bgr: np.ndarray) -> PersonExtraction:
        h, w = image_bgr.shape[:2]
        alpha = None
        backend = "none"

        if self.use_birefnet:
            try:
                alpha = self._extract_birefnet(image_bgr)
                backend = "birefnet"
            except Exception as exc:
                print(f"[stage0] BiRefNet failed ({exc}); trying SAM2/GrabCut")

        if alpha is None:
            try:
                alpha = self._extract_sam2(image_bgr)
                backend = "sam2"
            except Exception as exc:
                print(f"[stage0] SAM2 failed ({exc}); using GrabCut")
                alpha = self._extract_grabcut(image_bgr)
                backend = "grabcut"

        alpha = self._clean_alpha(alpha.astype(np.float32))
        self.backend = backend

        ys, xs = np.where(alpha > 0.1)
        if len(xs) == 0:
            return self._fallback_no_person(image_bgr, backend)

        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        pad_x = int((x2 - x1 + 1) * 0.05)
        pad_y = int((y2 - y1 + 1) * 0.05)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w - 1, x2 + pad_x)
        y2 = min(h - 1, y2 + pad_y)
        bbox = (x1, y1, x2 - x1 + 1, y2 - y1 + 1)

        person_mask = (alpha > 0.5).astype(np.uint8)
        person_rgba = np.dstack([image_bgr, (alpha * 255).astype(np.uint8)])
        white = np.full_like(image_bgr, 255)
        person_bgr = self._alpha_composite(image_bgr, white, alpha)

        return PersonExtraction(
            person_rgba=person_rgba,
            person_bgr=person_bgr,
            alpha_matte=alpha,
            person_mask=person_mask,
            full_original=image_bgr.copy(),
            bbox=bbox,
            center=((x1 + x2) // 2, (y1 + y2) // 2),
            backend=backend,
        )

    def _extract_birefnet(self, image_bgr: np.ndarray) -> np.ndarray:
        import torch
        from torchvision import transforms

        model = self._load_birefnet()
        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        transform = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        inp = transform(pil).unsqueeze(0).to(self.device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(inp)
            # BiRefNet variants return list/tuple of preds
            pred = out[-1] if isinstance(out, (list, tuple)) else out
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]
            pred = pred.sigmoid().float().cpu()
        if pred.ndim == 4:
            pred = pred[0, 0]
        elif pred.ndim == 3:
            pred = pred[0]
        pred_u8 = (pred.numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pred_resized = cv2.resize(
            pred_u8, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        return pred_resized.astype(np.float32) / 255.0

    def _load_birefnet(self):
        if self._birefnet is not None:
            return self._birefnet
        import torch
        from transformers import AutoModelForImageSegmentation

        print(f"[stage0] Loading BiRefNet ({self.birefnet_model_id}) on {self.device}...")
        # transformers 4.49 rejects dtype=; newer accepts it. Always force fp32 after load.
        try:
            self._birefnet = AutoModelForImageSegmentation.from_pretrained(
                self.birefnet_model_id,
                trust_remote_code=True,
            )
        except Exception:
            self._birefnet = AutoModelForImageSegmentation.from_pretrained(
                self.birefnet_model_id,
                trust_remote_code=True,
                torch_dtype=torch.float32,
            )
        self._birefnet = self._birefnet.to(self.device)
        self._birefnet.float().eval()
        return self._birefnet

    def _extract_sam2(self, image_bgr: np.ndarray) -> np.ndarray:
        """SAM2 if available (transformers>=4.51), else SAM vit-base."""
        import torch
        from PIL import Image as PILImage

        if self._sam_model is None:
            self._sam_model, self._sam_processor, backend = self._load_sam_stack()
            print(f"[stage0] SAM fallback backend={backend}")

        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = PILImage.fromarray(rgb)
        cx, cy = w // 2, h // 2
        inputs = self._sam_processor(
            images=pil,
            input_points=[[[[cx, cy]]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self._sam_model(**inputs)

        pred = outputs.pred_masks
        low = pred
        while low.ndim > 3:
            if low.shape[0] == 1:
                low = low[0]
            else:
                flat = low.reshape(-1, low.shape[-2], low.shape[-1])
                areas = [float(m.sum()) for m in flat]
                low = flat[int(np.argmax(areas))]
                break
        if low.ndim == 3:
            areas = [float(m.sum()) for m in low]
            low = low[int(np.argmax(areas))]

        best = (
            torch.nn.functional.interpolate(
                low.unsqueeze(0).unsqueeze(0).float(),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze()
            .cpu()
            .numpy()
        )
        best = (best > 0.0).astype(np.float32)
        return self._soften_binary(best)

    def _load_sam_stack(self):
        """Prefer SAM2; fall back to SAM vit-base (works on transformers 4.49)."""
        try:
            from transformers import Sam2Model, Sam2Processor

            model_id = "facebook/sam2.1-hiera-base-plus"
            processor = Sam2Processor.from_pretrained(model_id)
            model = Sam2Model.from_pretrained(model_id).to(self.device).eval()
            return model, processor, "sam2"
        except Exception as exc:
            print(f"[stage0] Sam2 unavailable ({exc}); using SAM vit-base")
            from transformers import SamModel, SamProcessor

            model_id = "facebook/sam-vit-base"
            processor = SamProcessor.from_pretrained(model_id)
            model = SamModel.from_pretrained(model_id).to(self.device).eval()
            return model, processor, "sam-vit-base"

    def _extract_grabcut(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        # Center box covering most of the subject
        x0, y0 = int(w * 0.12), int(h * 0.05)
        x1, y1 = int(w * 0.88), int(h * 0.98)
        rect = (x0, y0, x1 - x0, y1 - y0)
        mask = np.zeros((h, w), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(image_bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(
            np.float32
        )
        return self._soften_binary(binary)

    @staticmethod
    def _soften_binary(mask: np.ndarray) -> np.ndarray:
        m = (mask > 0.5).astype(np.uint8)
        dist_fg = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        dist_bg = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
        alpha = np.zeros_like(dist_fg, dtype=np.float32)
        alpha[m > 0] = 1.0
        boundary = (dist_fg < 10) & (dist_bg < 10)
        denom = dist_fg + dist_bg + 1e-8
        alpha[boundary] = dist_fg[boundary] / denom[boundary]
        return alpha

    @staticmethod
    def _clean_alpha(alpha: np.ndarray) -> np.ndarray:
        h, w = alpha.shape
        min_area = h * w * 0.001
        binary = (alpha > 0.5).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        cleaned = np.zeros_like(alpha)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] > min_area:
                cleaned[labels == i] = alpha[labels == i]
        return cleaned

    @staticmethod
    def _alpha_composite(fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        a = alpha[:, :, None]
        return (fg.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)).astype(np.uint8)

    def _fallback_no_person(self, image_bgr: np.ndarray, backend: str) -> PersonExtraction:
        h, w = image_bgr.shape[:2]
        alpha = np.ones((h, w), dtype=np.float32)
        return PersonExtraction(
            person_rgba=np.dstack([image_bgr, np.full((h, w), 255, np.uint8)]),
            person_bgr=image_bgr.copy(),
            alpha_matte=alpha,
            person_mask=np.ones((h, w), dtype=np.uint8),
            full_original=image_bgr.copy(),
            bbox=(0, 0, w, h),
            center=(w // 2, h // 2),
            backend=f"{backend}-fullframe",
        )

    def unload(self) -> None:
        for attr in ("_birefnet", "_sam_model", "_sam_processor"):
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[stage0] Unloaded person extractor")


def composite_back(
    vton_person_bgr: np.ndarray,
    original_bgr: np.ndarray,
    alpha_matte: np.ndarray,
) -> np.ndarray:
    """Stage 7: blend VTON person onto original background with soft alpha."""
    if vton_person_bgr.shape[:2] != original_bgr.shape[:2]:
        vton_person_bgr = cv2.resize(
            vton_person_bgr,
            (original_bgr.shape[1], original_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    a = alpha_matte.astype(np.float32)
    if a.max() > 1.0:
        a = a / 255.0
    if a.shape[:2] != original_bgr.shape[:2]:
        a = cv2.resize(a, (original_bgr.shape[1], original_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return PersonExtractor._alpha_composite(vton_person_bgr, original_bgr, a)
