"""
Stage 5: Union-Mask Original-Base Blend
=======================================
Preserves original body structure, face, hair, hands, arms, and background.

Paste zone = (old garment ∪ new garment) − identity (face/hair/hands/neck).
This erases ghost sleeves when the new design is shorter than the old one,
while keeping IDM's exact garment design/shape/colors.

final = original * (1 - α) + idm * α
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
    """Union-mask compositor: original base + IDM garment in union − identity."""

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
        high_neck: bool = False,
    ) -> Image.Image:
        if original.size != tryon_result.size:
            original = original.resize(tryon_result.size, Image.LANCZOS)

        w, h = original.size
        orig = np.array(original.convert("RGB"), dtype=np.float32)
        tryon = np.array(tryon_result.convert("RGB"), dtype=np.float32)
        parse = self._parse_labels(model_parse, (w, h))
        cat = _normalize_category(category)

        kp_native = self._extract_pose_keypoints(original)
        if kp_native is not None:
            keypoints = kp_native

        alpha = self._union_blend_alpha(
            parse=parse,
            cat=cat,
            orig=orig,
            tryon=tryon,
            size=(w, h),
            hair_alpha=hair_alpha,
            keypoints=keypoints,
            inpaint_mask=inpaint_mask,
            edge_feather_px=edge_feather_px,
            high_neck=high_neck,
        )

        blended = np.clip(orig * (1.0 - alpha) + tryon * alpha, 0, 255).astype(
            np.uint8
        )
        blended = self._erase_ghost_residue(blended, orig.astype(np.uint8), parse)
        return Image.fromarray(blended)

    def _union_blend_alpha(
        self,
        parse: np.ndarray,
        cat: str,
        orig: np.ndarray,
        tryon: np.ndarray,
        size: Tuple[int, int],
        hair_alpha: Optional[Image.Image],
        keypoints: Optional[dict],
        inpaint_mask: Optional[Image.Image],
        edge_feather_px: int,
        high_neck: bool = False,
    ) -> np.ndarray:
        """
        Step A: union_mask = old_garment ∪ new_garment
        Step B: final = union − (face+hair+hands+neck); soft outer edge
        Step C: returns α for original*(1-α) + idm*α
        """
        w, h = size

        # ── Step A: old garment from semantic parse ──
        old_garment = self._old_garment_mask(parse, cat)

        # ── Step A: new garment from IDM (diff + inpaint proxy + optional dilate) ──
        new_garment = self._new_garment_mask(
            parse, cat, orig, tryon, size, inpaint_mask, old_garment
        )

        # Only paste old garment pixels where IDM was actually allowed to
        # replace them. Unconditionally unioning all old cloth restores old
        # sleeves outside a short/half-sleeve inpaint mask.
        old_inpaint = np.zeros_like(old_garment)
        if inpaint_mask is not None:
            inp = np.array(inpaint_mask.convert("L").resize((w, h), Image.NEAREST))
            old_inpaint = cv2.bitwise_and(
                old_garment, (inp > 64).astype(np.uint8) * 255
            )
        union = np.maximum(new_garment, old_inpaint)

        # Clamp to person (+ small fringe) so bg/halls never get IDM pasted
        person = (parse != LIP_LABEL["background"]).astype(np.uint8) * 255
        person = cv2.morphologyEx(
            person, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), 2
        )
        near_person = cv2.dilate(
            person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1
        )
        union = cv2.bitwise_and(union, near_person)

        # ── Step B: protect identity — face, hair, hands ONLY.
        # Neck is NEVER preserved: the target garment defines the neckline.
        identity = self._identity_protect_mask(
            parse, hair_alpha, keypoints, size, orig, protect_neck=False
        )
        union[identity > 0] = 0

        # Soft feather ONLY on outer edges (radius ~5–8)
        sigma = max(1.6, float(edge_feather_px) * 0.9)
        soft = cv2.GaussianBlur(union.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma)
        # Keep interior strong so old garment is fully replaced (no ghost sleeves)
        soft = np.where(soft > 0.12, np.maximum(soft, 0.88), soft)
        soft = soft * (near_person.astype(np.float32) / 255.0)
        soft = np.clip(soft, 0.0, 1.0)

        if soft.max() < 1e-3:
            # Fallback: old garment only (still identity-safe)
            soft = (old_garment > 0).astype(np.float32)
            soft[identity > 0] = 0.0
            soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=sigma)
            soft = np.clip(soft, 0.0, 1.0)

        # Stash masks for the ghost eraser that runs after blending.
        self._last_union = union
        self._last_identity = identity
        self._last_old_garment = old_garment

        return soft[..., np.newaxis]

    def _erase_ghost_residue(
        self, blended: np.ndarray, orig: np.ndarray, parse: np.ndarray
    ) -> np.ndarray:
        """Vision eraser for old-garment fringes that survived masking.

        Pixels whose color matches the ORIGINAL garment but sit just outside
        the pasted union (collar rings, shoulder halos, sleeve shadows) are
        ghost residue: the parse missed them, so IDM never repainted them.
        They are OpenCV-inpainted from surrounding content instead of keeping
        the old cloth.
        """
        union = getattr(self, "_last_union", None)
        identity = getattr(self, "_last_identity", None)
        old_garment = getattr(self, "_last_old_garment", None)
        if union is None or old_garment is None or int(old_garment.max()) == 0:
            return blended

        h, w = old_garment.shape[:2]
        lab = cv2.cvtColor(orig, cv2.COLOR_RGB2LAB).astype(np.float32)

        core = cv2.erode(
            old_garment, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), 1
        )
        if int(np.count_nonzero(core)) < 400:
            core = old_garment
        samples = lab[core > 0].reshape(-1, 3)
        if len(samples) < 400:
            return blended
        if len(samples) > 20000:
            samples = samples[:: max(1, len(samples) // 20000)]

        # Up to 3 dominant garment colors (handles layered/two-tone garments).
        k = 3 if len(samples) >= 3000 else 1
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
        _, _, centers = cv2.kmeans(
            samples.astype(np.float32), k, None, criteria, 2,
            cv2.KMEANS_PP_CENTERS,
        )

        dist = np.full((h, w), np.inf, dtype=np.float32)
        for c in centers:
            d = np.sqrt(np.sum((lab - c[None, None, :]) ** 2, axis=2))
            dist = np.minimum(dist, d)
        color_match = (dist < 22.0).astype(np.uint8) * 255

        # Only near the garment area, never inside pasted region or identity.
        ring = cv2.dilate(
            np.maximum(union, old_garment),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
            1,
        )
        residual = cv2.bitwise_and(color_match, ring)
        residual = cv2.bitwise_and(residual, cv2.bitwise_not(union))
        if identity is not None:
            residual = cv2.bitwise_and(residual, cv2.bitwise_not(identity))

        # Drop specks; keep only meaningful fringes.
        residual = cv2.morphologyEx(
            residual, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1,
        )
        n, labels, stats, _ = cv2.connectedComponentsWithStats(residual, 8)
        cleaned = np.zeros_like(residual)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) >= 40:
                cleaned[labels == i] = 255
        residual = cleaned

        residual_px = int(np.count_nonzero(residual))
        union_px = max(1, int(np.count_nonzero(union)))
        # Safety valve: a huge "residual" means the color model latched onto
        # background/skin — erasing would destroy the image.
        if residual_px == 0 or residual_px > int(0.25 * union_px):
            return blended

        residual = cv2.dilate(
            residual, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1
        )
        print(f"   🧽 ghost eraser: inpainting {residual_px}px of old-garment residue", flush=True)
        return cv2.inpaint(blended, residual, 5, cv2.INPAINT_TELEA)

    def _old_garment_mask(self, parse: np.ndarray, cat: str) -> np.ndarray:
        mask = np.zeros(parse.shape, dtype=np.uint8)
        for lid in self._garment_labels(cat):
            mask = np.maximum(mask, (parse == lid).astype(np.uint8) * 255)
        # Slight dilate so hem/sleeve fringe of old clothes is fully covered
        mask = cv2.dilate(
            mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), 1
        )
        return mask

    def _new_garment_mask(
        self,
        parse: np.ndarray,
        cat: str,
        orig: np.ndarray,
        tryon: np.ndarray,
        size: Tuple[int, int],
        inpaint_mask: Optional[Image.Image],
        old_garment: np.ndarray,
    ) -> np.ndarray:
        """
        New garment region from Stage-4 IDM:
        - pixels that changed vs original near the try-on zone
        - union Stage-3 inpaint proxy (where IDM was allowed to paint)
        """
        w, h = size
        diff = np.mean(np.abs(tryon - orig), axis=2)
        changed = ((diff > 18.0).astype(np.uint8) * 255)

        # Search neighborhood around old clothes + inpaint
        search = old_garment.copy()
        if inpaint_mask is not None:
            inp = np.array(inpaint_mask.convert("L").resize((w, h), Image.NEAREST))
            search = np.maximum(search, (inp > 64).astype(np.uint8) * 255)

        search = cv2.dilate(
            search, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)), 1
        )
        person = (parse != LIP_LABEL["background"]).astype(np.uint8) * 255
        search = np.maximum(search, person)

        new_from_diff = cv2.bitwise_and(changed, search)

        # Inpaint proxy = where IDM was asked to regenerate (covers shorter sleeves)
        new_from_inpaint = np.zeros((h, w), dtype=np.uint8)
        if inpaint_mask is not None:
            inp = np.array(inpaint_mask.convert("L").resize((w, h), Image.NEAREST))
            new_from_inpaint = (inp > 64).astype(np.uint8) * 255

        new_g = np.maximum(new_from_diff, new_from_inpaint)
        new_g = cv2.morphologyEx(
            new_g,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=2,
        )
        # Include parse arms for upper try-on when IDM painted sleeves there
        if cat in ("upper_body", "dresses"):
            arms = (
                (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
            ).astype(np.uint8) * 255
            arm_changed = cv2.bitwise_and(arms, changed)
            if inpaint_mask is not None:
                inp = np.array(
                    inpaint_mask.convert("L").resize((w, h), Image.NEAREST)
                )
                arm_changed = cv2.bitwise_and(
                    arm_changed, (inp > 64).astype(np.uint8) * 255
                )
            new_g = np.maximum(new_g, arm_changed)

        return new_g

    def _identity_protect_mask(
        self,
        parse: np.ndarray,
        hair_alpha: Optional[Image.Image],
        keypoints: Optional[dict],
        size: Tuple[int, int],
        orig: np.ndarray,
        protect_neck: bool = True,
    ) -> np.ndarray:
        """Keep identity regions; allow high-neck garments to replace the neck."""
        w, h = size
        ex = np.zeros((h, w), dtype=np.uint8)
        protected_labels = [
            LIP_LABEL["hat"],
            LIP_LABEL["hair"],
            LIP_LABEL["sunglasses"],
            LIP_LABEL["head"],
            LIP_LABEL["bag"],
        ]
        if protect_neck:
            protected_labels.append(LIP_LABEL["neck"])
        for lid in protected_labels:
            ex = np.maximum(ex, (parse == lid).astype(np.uint8) * 255)

        if hair_alpha is not None:
            ha = np.array(hair_alpha.convert("L").resize((w, h), Image.BILINEAR))
            ex = np.maximum(ex, (ha > 40).astype(np.uint8) * 255)

        # Hands / wrist tips (pose disks + skin near wrists)
        hands = self._hands_mask(parse, keypoints, size, orig)
        ex = np.maximum(ex, hands)

        if ex.max() > 0:
            ex = cv2.dilate(
                ex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), 1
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
                r = max(14, int(0.032 * w))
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
    def _garment_labels(cat: str) -> set:
        if cat == "lower_body":
            return {
                LIP_LABEL["skirt"],
                LIP_LABEL["pants"],
                LIP_LABEL["belt"],
            }
        if cat == "dresses":
            return {
                LIP_LABEL["upper_clothes"],
                LIP_LABEL["dress"],
                LIP_LABEL["skirt"],
                LIP_LABEL["pants"],
                LIP_LABEL["scarf"],
            }
        return {
            LIP_LABEL["upper_clothes"],
            LIP_LABEL["dress"],
            LIP_LABEL["scarf"],
        }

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
        """green = original kept, red = union paste zone, dark outline = full body."""
        w, h = size
        parse = self._parse_labels(model_parse, (w, h))
        cat = _normalize_category(category)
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

        alpha = self._union_blend_alpha(
            parse,
            cat,
            orig,
            tryon,
            (w, h),
            None,
            kp,
            inpaint_mask,
            edge_feather_px=6,
            high_neck=False,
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
