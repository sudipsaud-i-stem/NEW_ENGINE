"""
Stage 5: Inpaint-authoritative original-base blend
==================================================
IDM already painted the editable mask. Stage 5 must NOT:

  • restore / re-paste the old garment
  • preserve the old neck
  • erase or rewrite pixels inside the painted region

It only:
  • keep IDM inside the painted (inpaint) mask
  • restore original face / hair / hands (identity)
  • keep original everywhere outside the painted mask
  • soft-edge the painted boundary to body shape

final = original * (1 - α) + idm * α
where α ≈ inpaint_mask − identity  (never old_garment)
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.models.mask2former_parser import LIP_LABEL


def _normalize_category(category: str) -> str:
    c = (category or "upper_body").strip().lower()
    if c in ("saree", "lehenga", "dresses", "dress"):
        return "dresses"
    if c in ("lower_body", "pants", "skirt", "trousers"):
        return "lower_body"
    return "upper_body"


class ParsingCompositor:
    """Blend IDM into the original using the inpaint mask only."""

    def composite(
        self,
        original: Image.Image,
        tryon_result: Image.Image,
        model_parse: Image.Image,
        category: str = "upper_body",
        hair_alpha: Optional[Image.Image] = None,
        edge_feather_px: int = 6,
        garment_expand_px: int = 0,
        keypoints: Optional[dict] = None,
        inpaint_mask: Optional[Image.Image] = None,
        high_neck: bool = False,  # kept for API compat; neck is never protected
    ) -> Image.Image:
        if original.size != tryon_result.size:
            original = original.resize(tryon_result.size, Image.LANCZOS)

        w, h = original.size
        orig = np.array(original.convert("RGB"), dtype=np.float32)
        tryon = np.array(tryon_result.convert("RGB"), dtype=np.float32)
        parse = self._parse_labels(model_parse, (w, h))

        kp_native = self._extract_pose_keypoints(original)
        if kp_native is not None:
            keypoints = kp_native

        alpha = self._painted_blend_alpha(
            parse=parse,
            orig=orig,
            tryon=tryon,
            size=(w, h),
            hair_alpha=hair_alpha,
            keypoints=keypoints,
            inpaint_mask=inpaint_mask,
            edge_feather_px=edge_feather_px,
        )

        blended = np.clip(orig * (1.0 - alpha) + tryon * alpha, 0, 255).astype(
            np.uint8
        )
        # Outside-only cleanup of old-garment fringes (never touches painted α).
        blended = self._erase_unpainted_old_garment_fringe(
            blended, orig.astype(np.uint8), parse, alpha[..., 0]
        )
        return Image.fromarray(blended)

    def _painted_blend_alpha(
        self,
        parse: np.ndarray,
        orig: np.ndarray,
        tryon: np.ndarray,
        size: Tuple[int, int],
        hair_alpha: Optional[Image.Image],
        keypoints: Optional[dict],
        inpaint_mask: Optional[Image.Image],
        edge_feather_px: int,
    ) -> np.ndarray:
        """α from the Stage-3/4 inpaint mask only — old garment never enters."""
        w, h = size

        painted = np.zeros((h, w), dtype=np.uint8)
        if inpaint_mask is not None:
            inp = np.array(inpaint_mask.convert("L").resize((w, h), Image.NEAREST))
            painted = (inp > 64).astype(np.uint8) * 255
        else:
            # Fallback: pixels that actually changed — still no old-garment union.
            diff = np.mean(np.abs(tryon - orig), axis=2)
            painted = ((diff > 18.0).astype(np.uint8) * 255)
            person = (parse != LIP_LABEL["background"]).astype(np.uint8) * 255
            painted = cv2.bitwise_and(painted, person)

        # Tiny close to bridge 1px holes; do NOT grow into old clothes outside mask.
        painted = cv2.morphologyEx(
            painted,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )

        # Identity restore: face / hair / hands ONLY. Neck is never restored —
        # the painted garment owns the neckline.
        identity = self._identity_protect_mask(
            parse, hair_alpha, keypoints, size, orig, protect_neck=False
        )
        painted[identity > 0] = 0

        # Soft edge on the painted boundary only; keep interior fully IDM.
        sigma = max(1.2, float(edge_feather_px) * 0.7)
        soft = cv2.GaussianBlur(painted.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma)
        soft = np.where(soft > 0.15, np.maximum(soft, 0.95), soft)
        soft[identity > 0] = 0.0
        soft = np.clip(soft, 0.0, 1.0)

        if soft.max() < 1e-3:
            # Last resort: use painted binary without old garment.
            soft = (painted > 0).astype(np.float32)
            soft[identity > 0] = 0.0

        self._last_painted = painted
        self._last_identity = identity
        return soft[..., np.newaxis]

    def _erase_unpainted_old_garment_fringe(
        self,
        blended: np.ndarray,
        orig: np.ndarray,
        parse: np.ndarray,
        alpha: np.ndarray,
    ) -> np.ndarray:
        """Remove old-cloth rings OUTSIDE the painted region only.

        Never inpaint / alter pixels where α is high (IDM already painted).
        """
        painted = getattr(self, "_last_painted", None)
        if painted is None:
            return blended

        # Old upper-clothes labels that sit just outside the painted mask.
        # LIP has no separate "coat" class — coats map to upper_clothes.
        old_labels = (
            (parse == LIP_LABEL["upper_clothes"])
            | (parse == LIP_LABEL["dress"])
            | (parse == LIP_LABEL["scarf"])
        ).astype(np.uint8) * 255
        if int(old_labels.max()) == 0:
            return blended

        outside = (painted == 0).astype(np.uint8) * 255
        # Near the painted edge only (fringe), not the whole outfit.
        ring = cv2.dilate(
            painted, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), 1
        )
        residual = cv2.bitwise_and(old_labels, outside)
        residual = cv2.bitwise_and(residual, ring)
        # Never touch strong IDM pixels.
        residual[alpha > 0.35] = 0

        residual_px = int(np.count_nonzero(residual))
        if residual_px < 40 or residual_px > int(0.15 * max(1, np.count_nonzero(painted))):
            return blended

        residual = cv2.dilate(
            residual, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1
        )
        print(
            f"   🧽 stage5 fringe erase: {residual_px}px old-garment outside paint",
            flush=True,
        )
        return cv2.inpaint(blended, residual, 3, cv2.INPAINT_TELEA)

    def _identity_protect_mask(
        self,
        parse: np.ndarray,
        hair_alpha: Optional[Image.Image],
        keypoints: Optional[dict],
        size: Tuple[int, int],
        orig: np.ndarray,
        protect_neck: bool = False,
    ) -> np.ndarray:
        """Face / hair / hands only. Neck is never protected."""
        w, h = size
        ex = np.zeros((h, w), dtype=np.uint8)
        for lid in (
            LIP_LABEL["hat"],
            LIP_LABEL["hair"],
            LIP_LABEL["sunglasses"],
            LIP_LABEL["head"],
            LIP_LABEL["bag"],
        ):
            ex = np.maximum(ex, (parse == lid).astype(np.uint8) * 255)
        # Explicitly ignore neck even if a caller passes protect_neck=True.
        _ = protect_neck

        if hair_alpha is not None:
            ha = np.array(hair_alpha.convert("L").resize((w, h), Image.BILINEAR))
            ex = np.maximum(ex, (ha > 40).astype(np.uint8) * 255)

        hands = self._hands_mask(parse, keypoints, size, orig)
        ex = np.maximum(ex, hands)

        # Small dilate — large disks were eating into painted collar/neck.
        if ex.max() > 0:
            ex = cv2.dilate(
                ex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), 1
            )
        return ex

    def _hands_mask(
        self,
        parse: np.ndarray,
        keypoints: Optional[dict],
        size: Tuple[int, int],
        orig: np.ndarray,
    ) -> np.ndarray:
        w, h = size
        hands = np.zeros((h, w), dtype=np.uint8)
        if keypoints is not None:
            kp = self._kp_xy(keypoints, size)
            if kp is not None:
                r = max(12, int(0.028 * w))
                for wi in (4, 7):
                    if wi < len(kp) and kp[wi, 0] > 1 and kp[wi, 1] > 1:
                        cx, cy = int(round(kp[wi, 0])), int(round(kp[wi, 1]))
                        cv2.circle(hands, (cx, cy), r, 255, -1, cv2.LINE_AA)

        arms = (
            (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
        ).astype(np.uint8) * 255
        if arms.max() > 0:
            tip = cv2.erode(
                arms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), 3
            )
            hands = np.maximum(hands, tip)

        skin = self._skin_likelihood(orig)
        hands = cv2.bitwise_and(hands, (skin > 0.35).astype(np.uint8) * 255)
        return hands

    @staticmethod
    def _skin_likelihood(rgb: np.ndarray) -> np.ndarray:
        img = np.clip(rgb, 0, 255).astype(np.uint8)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        cr, cb = ycrcb[..., 1], ycrcb[..., 2]
        return (
            (cr > 133) & (cr < 173) & (cb > 77) & (cb < 127)
        ).astype(np.float32)

    @staticmethod
    def _kp_xy(keypoints: dict, size: Tuple[int, int]) -> Optional[np.ndarray]:
        w, h = size
        kp_raw = keypoints.get("pose_keypoints_2d") if isinstance(keypoints, dict) else None
        if kp_raw is None:
            return None
        kp = np.array(kp_raw, dtype=np.float32).reshape(-1, 2).copy()
        if kp[:, 0].max() <= 400 and kp[:, 1].max() <= 530 and (w > 500 or h > 600):
            kp[:, 0] *= w / 384.0
            kp[:, 1] *= h / 512.0
        return kp

    @staticmethod
    def _extract_pose_keypoints(image: Image.Image) -> Optional[dict]:
        try:
            import mediapipe as mp

            rgb = np.array(image.convert("RGB"))
            h, w = rgb.shape[:2]
            with mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
            ) as pose:
                result = pose.process(rgb)
            if not result.pose_landmarks:
                return None
            mp_to_op = {
                0: 0, 11: 5, 12: 2, 13: 6, 14: 3, 15: 7, 16: 4,
                23: 11, 24: 8, 25: 12, 26: 9, 27: 13, 28: 10,
            }
            pts = np.zeros((18, 2), dtype=np.float32)
            vis = np.zeros(18, dtype=np.float32)
            for mp_i, op_i in mp_to_op.items():
                lm = result.pose_landmarks.landmark[mp_i]
                if lm.visibility < 0.25:
                    continue
                pts[op_i] = [lm.x * w, lm.y * h]
                vis[op_i] = lm.visibility
            if vis[2] > 0 and vis[5] > 0:
                pts[1] = (pts[2] + pts[5]) / 2.0
            return {"pose_keypoints_2d": pts.reshape(-1).tolist()}
        except Exception:
            return None

    @staticmethod
    def _parse_labels(model_parse: Image.Image, size: tuple) -> np.ndarray:
        w, h = size
        if model_parse.mode in ("L", "P", "I;16"):
            parse = np.array(model_parse.resize((w, h), Image.NEAREST))
        else:
            arr = np.array(model_parse.resize((w, h), Image.NEAREST))
            parse = arr[..., 0] if arr.ndim == 3 else arr
            if parse.max() > 40:
                arr3 = arr if arr.ndim == 3 else None
                if arr3 is not None and not np.allclose(arr3[..., 0], arr3[..., 1], atol=2):
                    parse = (
                        np.any(arr3 > 8, axis=2).astype(np.uint8)
                        * LIP_LABEL["upper_clothes"]
                    )
        return parse.astype(np.uint8)

    def build_keep_mask_visualization(
        self,
        model_parse: Image.Image,
        category: str,
        size: tuple,
        original: Optional[Image.Image] = None,
        tryon_result: Optional[Image.Image] = None,
        keypoints: Optional[dict] = None,
        inpaint_mask: Optional[Image.Image] = None,
    ) -> Image.Image:
        """green = original kept, red = painted zone, dark outline = body."""
        w, h = size
        parse = self._parse_labels(model_parse, (w, h))
        if original is None:
            original = Image.new("RGB", (w, h), (128, 128, 128))
        if tryon_result is None:
            tryon_result = original
        if original.size != (w, h):
            original = original.resize((w, h), Image.LANCZOS)
        if tryon_result.size != (w, h):
            tryon_result = tryon_result.resize((w, h), Image.LANCZOS)
        orig = np.array(original.convert("RGB"), dtype=np.float32)
        tryon = np.array(tryon_result.convert("RGB"), dtype=np.float32)
        kp = self._extract_pose_keypoints(original) or keypoints

        alpha = self._painted_blend_alpha(
            parse, orig, tryon, (w, h), None, kp, inpaint_mask, edge_feather_px=6
        )
        zone = alpha[..., 0] if alpha.ndim == 3 else alpha

        person = (parse != LIP_LABEL["background"]).astype(np.uint8) * 255
        person = cv2.morphologyEx(
            person, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), 2
        )
        outline = cv2.morphologyEx(
            person, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )

        vis = np.zeros((h, w, 3), dtype=np.uint8)
        vis[zone < 0.25] = [40, 180, 80]
        vis[zone >= 0.25] = [220, 60, 60]
        vis[outline > 0] = [160, 20, 20]
        return Image.fromarray(vis)
