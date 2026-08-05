"""Stage 2: Occluder detection (Grounding DINO + SAM) with safe fallback."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import VtonPrepConfig


class OccluderDetector:
    """
    Detect things that must not be edited (phone, bag, bottle, ...).

    Preferred stack: Grounding DINO boxes → SAM/SAM2 masks.
    Falls back to empty protect mask if models are unavailable.
    """

    def __init__(self, config: VtonPrepConfig):
        self.config = config
        self.device = self._resolve_device(config.device)
        self._dino = None
        self._dino_processor = None
        self._sam = None
        self._sam_processor = None
        self.backend = "none"
        # Lazy-load on first detect so Florence/SAM aren't competing at init

    def unload(self) -> None:
        """Free Grounding DINO / occluder SAM VRAM before Stage 4 editors."""
        for attr in ("_dino", "_dino_processor", "_sam", "_sam_processor"):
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
        if self.config.enable_occluders:
            print("[occluders] Unloaded (freed VRAM for Florence/SAM)")

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        if device:
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _try_load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            model_id = self.config.grounding_dino_model
            self._dino_processor = AutoProcessor.from_pretrained(model_id)
            self._dino = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(
                self.device
            )
            self._dino.eval()
            self.backend = "grounding_dino"
            print(f"[occluders] Loaded {model_id} on {self.device}")
        except Exception as exc:
            print(f"[occluders] Grounding DINO unavailable ({exc}); protect mask empty")
            self.backend = "none"

        # Optional SAM for nicer masks from boxes (off by default on 6GB)
        if self.config.enable_occluder_sam:
            try:
                from transformers import SamModel, SamProcessor

                self._sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
                self._sam = SamModel.from_pretrained("facebook/sam-vit-base").to(self.device)
                self._sam.eval()
                if self.backend == "grounding_dino":
                    self.backend = "grounding_dino+sam"
                print("[occluders] SAM ViT-B loaded for box->mask")
            except Exception as exc:
                self._sam = None
                self._sam_processor = None
                if self.backend == "grounding_dino+sam":
                    self.backend = "grounding_dino"
                print(f"[occluders] SAM optional load skipped: {exc}")
        elif self.backend == "grounding_dino":
            print("[occluders] Using box masks (occluder SAM disabled to save VRAM)")

    def detect(
        self,
        image_bgr: np.ndarray,
        person_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[dict]]:
        """Return (protect_mask uint8 {0,1}, detections list)."""
        h, w = image_bgr.shape[:2]
        protect = np.zeros((h, w), dtype=np.uint8)
        detections: List[dict] = []
        pm = None
        if person_mask is not None:
            pm = (person_mask > 0).astype(np.uint8)
            if pm.shape[:2] != (h, w):
                pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_NEAREST)

        if not self.config.enable_occluders:
            return protect, detections

        if self._dino is None:
            self._try_load()
        if self._dino is None:
            return protect, detections

        import torch
        from PIL import Image

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        text = ". ".join(self.config.occluder_prompts) + "."

        inputs = self._dino_processor(images=pil, text=text, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._dino(**inputs)

        # transformers post-process API varies slightly by version
        try:
            results = self._dino_processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=self.config.occluder_box_threshold,
                text_threshold=self.config.occluder_text_threshold,
                target_sizes=[(h, w)],
            )[0]
        except TypeError:
            results = self._dino_processor.post_process_grounded_object_detection(
                outputs,
                threshold=self.config.occluder_box_threshold,
                text_threshold=self.config.occluder_text_threshold,
                target_sizes=[(h, w)],
            )[0]

        boxes = results.get("boxes")
        scores = results.get("scores")
        labels = results.get("labels", results.get("text_labels", []))

        if boxes is None or len(boxes) == 0:
            return protect, detections

        boxes_np = boxes.detach().cpu().numpy() if hasattr(boxes, "detach") else np.asarray(boxes)
        scores_np = (
            scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
        )

        for i, box in enumerate(boxes_np):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            label = labels[i] if i < len(labels) else "occluder"
            if hasattr(label, "item"):
                label = str(label)
            score = float(scores_np[i]) if i < len(scores_np) else 0.0

            region = self._box_to_mask(rgb, (x1, y1, x2, y2), h, w)
            if pm is not None:
                region = region & pm
                # Skip detections that barely intersect the person
                if region.sum() < 16:
                    continue
            protect = np.maximum(protect, region)
            detections.append(
                {
                    "label": str(label),
                    "score": score,
                    "box": [x1, y1, x2, y2],
                }
            )

        out = (protect > 0).astype(np.uint8)
        if pm is not None:
            out = out & pm
        return out, detections

    def _box_to_mask(
        self,
        rgb: np.ndarray,
        box: Tuple[int, int, int, int],
        h: int,
        w: int,
    ) -> np.ndarray:
        x1, y1, x2, y2 = box
        mask = np.zeros((h, w), dtype=np.uint8)

        if self._sam is not None and self._sam_processor is not None:
            try:
                import torch
                from PIL import Image

                pil = Image.fromarray(rgb)
                inputs = self._sam_processor(
                    pil, input_boxes=[[[x1, y1, x2, y2]]], return_tensors="pt"
                )
                inputs = {
                    k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()
                }
                with torch.inference_mode():
                    out = self._sam(**inputs)
                masks = self._sam_processor.image_processor.post_process_masks(
                    out.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu(),
                )
                m = masks[0][0][0].numpy().astype(np.uint8)
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                return m
            except Exception:
                pass

        # Fallback: filled box with slight erosion so we don't over-protect
        mask[y1:y2, x1:x2] = 1
        return mask
