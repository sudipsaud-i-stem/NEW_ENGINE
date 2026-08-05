"""Florence-2 analyzer for VTON garment mask defects (structural + neckline)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


CATEGORY_PROMPTS: Dict[str, List[str]] = {
    "tops": [
        "the neckline of the shirt",
        "the collar of the shirt",
        "the shoulder seam of the shirt",
        "the sleeve edge of the shirt",
        "the bottom hem of the shirt",
    ],
    "bottoms": [
        "the waistband of the pants",
        "the pant leg opening",
    ],
    "one-pieces": [
        "the neckline of the dress",
        "the shoulder of the dress",
        "the waist seam of the dress",
    ],
}


class FlorenceVTONEditor:
    """
    Analyzer role: referring-expression segmentation of garment structure.

    Outputs targeted correction regions for SAM 2 to execute.
    Loads/unloads explicitly for low-VRAM machines.
    """

    TASK = "<REFERRING_EXPRESSION_SEGMENTATION>"

    def __init__(
        self,
        model_id: str = "microsoft/Florence-2-base",
        device: Optional[str] = None,
        max_prompts: int = 2,
        num_beams: int = 1,
        max_new_tokens: int = 256,
    ):
        self.model_id = model_id
        self.device = device or self._auto_device()
        self.max_prompts = max(1, int(max_prompts))
        self.num_beams = max(1, int(num_beams))
        self.max_new_tokens = max(64, int(max_new_tokens))
        self.processor = None
        self.model = None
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
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor

            from .florence_compat import ensure_generation_config, patch_florence_remote_code

            print(f"[florence] Loading {self.model_id} on {self.device}...")
            patch_florence_remote_code(self.model_id)

            self.processor = AutoProcessor.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            # Transformers 5 CLIPImageProcessor often ignores Florence's 768x768 size
            ip = getattr(self.processor, "image_processor", None)
            if ip is not None:
                try:
                    ip.size = {"height": 768, "width": 768}
                    if hasattr(ip, "crop_size"):
                        ip.crop_size = {"height": 768, "width": 768}
                    ip.do_resize = True
                    ip.do_center_crop = False
                except Exception:
                    pass
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            load_kwargs = dict(
                trust_remote_code=True,
                attn_implementation="eager",  # avoid SDPA crash on transformers 5.x
            )
            # transformers 5 prefers dtype=; older uses torch_dtype=
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, dtype=dtype, **load_kwargs
                ).to(self.device)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, torch_dtype=dtype, **load_kwargs
                ).to(self.device)
            self.model.eval()
            ensure_generation_config(self.model)
            self._tie_florence_embeddings()
            self._loaded = True
            print("[florence] Loaded OK")
            return True
        except Exception as exc:
            print(f"[florence] Unavailable: {exc}")
            self._loaded = False
            self.model = None
            self.processor = None
            return False

    def _tie_florence_embeddings(self) -> None:
        """
        Florence checkpoints store token embeddings as language_model.model.shared.
        Transformers 5 often leaves encoder/decoder embed_tokens + lm_head randomly
        initialized — retie them to shared.
        """
        try:
            lm = self.model.language_model
            shared = lm.model.shared
            lm.model.encoder.embed_tokens.weight = shared.weight
            lm.model.decoder.embed_tokens.weight = shared.weight
            if hasattr(lm, "lm_head"):
                lm.lm_head.weight = shared.weight
            if hasattr(self.model, "tie_weights"):
                try:
                    self.model.tie_weights()
                except Exception:
                    pass
            print("[florence] Tied shared embeddings to encoder/decoder/lm_head")
        except Exception as exc:
            print(f"[florence] Embedding tie skipped: {exc}")

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[florence] Unloaded")

    def analyze_defects(
        self,
        image_bgr: np.ndarray,
        raw_mask: np.ndarray,
        leakage_heatmap: np.ndarray,
        category: str,
    ) -> List[dict]:
        """Return correction tasks with target masks (capped for latency)."""
        if not self.load():
            return []

        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        tasks: List[dict] = []

        def _budget_left() -> bool:
            return len(tasks) < self.max_prompts

        # Priority: neckline / collar gap (tops & one-pieces)
        if category in ("tops", "one-pieces") and _budget_left():
            for expr in (
                "the neckline of the shirt",
                "the collar of the shirt",
                "the skin of the neck above the shirt collar",
            ):
                if not _budget_left():
                    break
                m = self._run_florence(pil, expr)
                if m is None or not np.any(m):
                    continue
                if "skin" in expr or "neck above" in expr:
                    target = self._neck_gap_band(m, raw_mask)
                else:
                    target = ((m > 0) & (raw_mask == 0)).astype(np.uint8)
                if np.any(target):
                    tasks.append(
                        {
                            "type": "neckline",
                            "prompt": expr,
                            "target_mask": target,
                        }
                    )
                    break  # one neckline task is enough

        # At most one structural prompt if budget remains
        if _budget_left():
            for expr in CATEGORY_PROMPTS.get(category, CATEGORY_PROMPTS["tops"]):
                if any(t.get("prompt") == expr for t in tasks):
                    continue
                m = self._run_florence(pil, expr)
                if m is None or not np.any(m):
                    continue
                missing = ((m > 0) & (raw_mask == 0)).astype(np.uint8)
                if np.any(missing):
                    tasks.append(
                        {
                            "type": "structural",
                            "prompt": expr,
                            "target_mask": missing,
                        }
                    )
                    break

        # Leakage-guided only when there is real signal and budget left
        high = leakage_heatmap > 0.3
        if _budget_left() and np.any(high) and float(high.mean()) > 0.002:
            desc = self._describe_leakage_region(high, category)
            m = self._run_florence(pil, desc)
            if m is not None and np.any(m):
                constrained = ((m > 0) & high & (raw_mask == 0)).astype(np.uint8)
                if not np.any(constrained):
                    dil = cv2.dilate(high.astype(np.uint8), np.ones((21, 21), np.uint8))
                    constrained = ((m > 0) & (dil > 0) & (raw_mask == 0)).astype(np.uint8)
                if np.any(constrained):
                    tasks.append(
                        {
                            "type": "leakage_fix",
                            "prompt": desc,
                            "target_mask": constrained,
                        }
                    )

        print(f"[florence] tasks={len(tasks)} (max={self.max_prompts})")
        return tasks

    def _run_florence(self, image: Image.Image, expression: str) -> Optional[np.ndarray]:
        import torch

        prompt = f"{self.TASK}{expression}"
        # Florence vision tower requires square feature maps → force 768x768 input
        image_sq = image
        if image.size != (768, 768):
            image_sq = image.resize((768, 768), Image.Resampling.BICUBIC)

        inputs = self.processor(text=prompt, images=image_sq, return_tensors="pt")
        model_dtype = next(self.model.parameters()).dtype
        casted = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                casted[k] = v
                continue
            if torch.is_floating_point(v):
                casted[k] = v.to(device=self.device, dtype=model_dtype)
            else:
                casted[k] = v.to(self.device)
        inputs = casted

        try:
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=self.max_new_tokens,
                    num_beams=self.num_beams,
                    do_sample=False,
                    use_cache=True,
                )
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            # Post-process in original image coordinates
            parsed = self.processor.post_process_generation(
                text, task=self.TASK, image_size=image.size
            )
        except Exception as exc:
            print(f"[florence] generate failed for '{expression}': {exc}")
            return None

        if self.TASK not in parsed:
            return None
        return self._polygons_to_mask(parsed[self.TASK], image.size)

    def _polygons_to_mask(self, result, image_size: Tuple[int, int]) -> Optional[np.ndarray]:
        w, h = image_size
        mask = np.zeros((h, w), dtype=np.uint8)

        polygons = []
        if isinstance(result, dict):
            polygons = result.get("polygons") or []
        elif isinstance(result, list):
            polygons = result
        else:
            return None

        for poly in polygons:
            # poly may be list of rings, each ring list of coords
            rings = poly if (isinstance(poly, list) and poly and isinstance(poly[0], list)) else [poly]
            for ring in rings:
                try:
                    flat = np.asarray(ring, dtype=np.float32).reshape(-1)
                    if flat.size < 6:
                        continue
                    pts = flat.reshape(-1, 2)
                    # Florence coords are often already in pixel space after post_process
                    if pts.max() <= 1.5:
                        pts[:, 0] *= w
                        pts[:, 1] *= h
                    pts_i = np.round(pts).astype(np.int32)
                    cv2.fillPoly(mask, [pts_i], 1)
                except Exception:
                    continue

        return mask if np.any(mask) else None

    @staticmethod
    def _neck_gap_band(skin_or_neck: np.ndarray, garment: np.ndarray) -> np.ndarray:
        """
        Turn neck-skin region into a thin add-band for garment extension:
        near garment top edge ∩ neck area.
        """
        g = (garment > 0).astype(np.uint8)
        neck = (skin_or_neck > 0).astype(np.uint8)
        top_band = cv2.dilate(g, np.ones((25, 25), np.uint8)) - g
        top_band = np.clip(top_band, 0, 1).astype(np.uint8)
        # Prefer upper half relative to garment bbox
        ys, xs = np.where(g > 0)
        if len(ys):
            y_cut = int(ys.min() + 0.35 * (ys.max() - ys.min() + 1))
            top_band[y_cut:, :] = 0
        band = ((top_band > 0) | ((neck > 0) & (g == 0))).astype(np.uint8)
        # Keep only connected to garment vicinity
        near = cv2.dilate(g, np.ones((35, 35), np.uint8))
        return ((band > 0) & (near > 0)).astype(np.uint8)

    @staticmethod
    def _describe_leakage_region(leakage_mask: np.ndarray, category: str) -> str:
        ys, xs = np.where(leakage_mask)
        if len(xs) == 0:
            return "the garment boundary"
        cy = float(ys.mean())
        h = leakage_mask.shape[0]
        if cy < h * 0.3:
            return "the upper shoulder and collar area of the garment"
        if cy < h * 0.6:
            return "the torso side seam of the garment"
        if category == "bottoms":
            return "the waistband and hip area of the pants"
        return "the lower hem of the garment"
