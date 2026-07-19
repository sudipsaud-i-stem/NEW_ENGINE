"""
Stage 3: South-Asia Preprocessing
==================================
DWPose + Mask2Former dual-mask + ViT-Matting hair alpha + DensePose.

Replaces the legacy OpenPose + bundled LIP-only parser path for Saree/Lehenga
accuracy on brown skin tones and heavy jewelry.
"""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import cv2
import torch
from PIL import Image

from app.config import settings
from app.models.dwpose_extractor import DWPoseExtractor
from app.models.mask2former_parser import Mask2FormerParser
from app.models.pulid_identity import PuLIDIdentityEncoder
from app.models.vit_matting import ViTHairMatting
from app.models.vton_types import PreprocessingBundle

VENDOR_ROOT = Path(__file__).resolve().parent.parent / "third_party" / "idm_vton"


def _ensure_vendor_path():
    vendor = str(VENDOR_ROOT)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


@contextmanager
def _vendor_cwd():
    prev = os.getcwd()
    try:
        os.chdir(VENDOR_ROOT)
        yield
    finally:
        os.chdir(prev)


class PreprocessingProcessor:
    """Orchestrates DWPose, Mask2Former dual-mask, ViT-Matting, DensePose."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dwpose = DWPoseExtractor()
        self.mask_parser = Mask2FormerParser()
        self.hair_matting = ViTHairMatting()
        self.pulid = PuLIDIdentityEncoder(device=self.device)
        self._densepose_args = None
        self._init_densepose()

    def _init_densepose(self):
        try:
            _ensure_vendor_path()
            with _vendor_cwd():
                import apply_net

                config_path = VENDOR_ROOT / "configs/densepose_rcnn_R_50_FPN_s1x.yaml"
                model_ckpt = VENDOR_ROOT / "ckpt/densepose/model_final_162be9.pkl"
                device_name = "cuda" if torch.cuda.is_available() else "cpu"
                self._densepose_args = apply_net.create_argument_parser().parse_args((
                    "show",
                    str(config_path),
                    str(model_ckpt),
                    "dp_segm",
                    "-v",
                    "--opts", "MODEL.DEVICE", device_name,
                ))
                print("[VTON] DensePose ready")
        except Exception as e:
            print(f"[VTON] DensePose init skipped: {e}")

    def run(
        self,
        person_image: Image.Image,
        category: str = "upper_body",
        width: int = 768,
        height: int = 1024,
        sleeve_length: str = "unknown",
    ) -> PreprocessingBundle:
        """
        Build full preprocessing bundle at target VTON resolution.

        sleeve_length: sleeveless|short|half|three_quarter|full|long|unknown
        Controls whether arm corridors are fully editable (full sleeve garment)
        or distal arms stay protected (short/sleeveless garment).
        """
        human_img = person_image.convert("RGB").resize((width, height), Image.LANCZOS)
        small_size = (384, 512)
        sleeve_length = self._normalize_sleeve(sleeve_length, category)

        # DWPose replaces OpenPose for draped-garment pose accuracy
        dwpose_out = self.dwpose.extract(human_img.resize(small_size, Image.LANCZOS))
        dwpose_skeleton = dwpose_out["skeleton"].resize((width, height), Image.LANCZOS)

        # Dual-mask: semantic (preserve jewelry/pallu) + controlnet (LIP-mapped geometry)
        dual = self.mask_parser.parse(human_img, size=small_size)

        # Soft hair alpha — prevents hard edges on dark South Asian hair
        hair_alpha = self.hair_matting.extract_hair_alpha(human_img, dual.semantic_mask)

        # Face bbox for PuLID spatial masking during generation
        _, face_bbox = self.pulid.extract_face(human_img)

        # Inpaint mask from LIP-mapped controlnet mask + DWPose keypoints
        # Punch intervening arms/hands/phone OUT of the white zone so IDM keeps pose.
        inpaint_mask, mask_gray = self._build_inpaint_mask(
            dual.controlnet_mask,
            dwpose_out.get("keypoints"),
            category,
            (width, height),
            person_rgb=human_img,
            sleeve_length=sleeve_length,
        )

        densepose = self._run_densepose(human_img.resize(small_size, Image.LANCZOS))
        densepose = densepose.resize((width, height), Image.LANCZOS)
        # Blank gray DensePose (missing cloudpickle / weights) → use LIP color pose instead.
        # Constant gray collapses IDM pose conditioning and destroys raised-arm quality.
        if self._is_blank_pose(densepose):
            densepose = self._parse_as_densepose_proxy(dual.controlnet_mask, (width, height))
            print("[VTON] stage=3 using LIP pose proxy (DensePose unavailable)")

        debug = {
            "human_parsing": dual.color_viz,
            "semantic_mask": dual.semantic_mask.convert("RGB"),
            "controlnet_mask": dual.controlnet_mask.convert("RGB"),
            "dwpose_skeleton": dwpose_skeleton,
            "densepose": densepose.copy(),
            "inpaint_mask": inpaint_mask.convert("RGB"),
            "mask_gray": mask_gray.convert("RGB"),
            "hair_alpha": hair_alpha.convert("RGB"),
        }

        return PreprocessingBundle(
            controlnet_mask=dual.controlnet_mask,
            semantic_mask=dual.semantic_mask,
            dwpose_skeleton=dwpose_skeleton,
            densepose=densepose,
            inpaint_mask=inpaint_mask,
            mask_gray=mask_gray,
            hair_alpha=hair_alpha,
            face_bbox=face_bbox,
            keypoints=dwpose_out.get("keypoints"),
            debug_images=debug,
        )

    def _normalize_keypoints(self, keypoints) -> dict:
        """Ensure OpenPose-compatible dict for utils_mask.get_mask_location."""
        if keypoints is None:
            return {"pose_keypoints_2d": [0.0] * 36}

        if isinstance(keypoints, dict) and "pose_keypoints_2d" in keypoints:
            kp = keypoints["pose_keypoints_2d"]
        else:
            kp = keypoints

        arr = np.array(kp, dtype=np.float32).reshape(-1, 2)
        if arr.shape[0] < 18:
            pad = np.zeros((18 - arr.shape[0], 2), dtype=np.float32)
            arr = np.vstack([arr, pad])
        arr = arr[:18]
        return {"pose_keypoints_2d": arr.flatten().tolist()}

    @staticmethod
    def _normalize_sleeve(sleeve_length: str, category: str) -> str:
        s = (sleeve_length or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "long": "full", "long_sleeve": "full", "full_sleeve": "full",
            "short_sleeve": "short", "half_sleeve": "half",
            "threequarter": "three_quarter", "3_4": "three_quarter",
        }
        s = aliases.get(s, s)
        cat = (category or "").lower()
        if s in {"", "unknown", "none"}:
            # Outerwear / dresses default to full so short-sleeve person wear
            # doesn't lock the try-on into half sleeves.
            if cat in {"jacket", "coat", "hoodie", "sweater", "upper_body", "dresses", "saree", "lehenga"}:
                return "full"
            return "short"
        return s

    @staticmethod
    def infer_sleeve_from_text(text: str, category: str = "upper_body") -> str:
        t = (text or "").lower()
        if any(k in t for k in ("sleeveless", "tank top", "tanktop", "halter")):
            return "sleeveless"
        if any(k in t for k in ("half sleeve", "half-sleeve")):
            return "half"
        if any(k in t for k in ("short sleeve", "short-sleeve", "t-shirt", "tee shirt")):
            return "short"
        if any(k in t for k in (
            "full sleeve", "long sleeve", "bomber", "varsity", "hoodie",
            "puffer", "parka", "blazer", "windbreaker", "sweatshirt",
        )):
            return "full"
        return PreprocessingProcessor._normalize_sleeve("unknown", category)

    def _build_inpaint_mask(
        self,
        controlnet_mask: Image.Image,
        keypoints,
        category: str,
        size: Tuple[int, int],
        person_rgb: Optional[Image.Image] = None,
        sleeve_length: str = "unknown",
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Build garment inpaint mask using LIP-mapped labels.

        After vendor get_mask_location, punch intervening arms/hands/bag/phone
        to BLACK so IDM-VTON preserves pose and held objects.
        White = regenerate garment; black = preserve original.
        """
        w, h = size
        keypoints = self._normalize_keypoints(keypoints)
        sleeve_length = self._normalize_sleeve(sleeve_length, category)
        try:
            _ensure_vendor_path()
            with _vendor_cwd():
                from utils_mask import get_mask_location

                parse_small = controlnet_mask.resize((384, 512), Image.NEAREST)
                mask, _mask_gray = get_mask_location("hd", category, parse_small, keypoints)
                # Upsample, then expand arms according to garment sleeve length
                mask = self._hard_resize_mask(mask, (w, h))
                parse_full = np.array(controlnet_mask.resize((w, h), Image.NEAREST))
                if parse_full.ndim == 3:
                    parse_full = parse_full[..., 0]
                person_arr = None
                if person_rgb is not None:
                    person_arr = np.array(
                        person_rgb.convert("RGB").resize((w, h), Image.LANCZOS)
                    )
                mask = self._expand_to_full_upper_body(
                    mask,
                    parse_full.astype(np.uint8),
                    keypoints,
                    category,
                    (w, h),
                    sleeve_length=sleeve_length,
                )
                # Hand tips / phone / face only — NEVER wipe sleeve corridors
                mask = self._punch_occlusion_from_inpaint(
                    mask,
                    parse_full.astype(np.uint8),
                    keypoints,
                    category,
                    (w, h),
                    person_arr,
                    hands_only=True,
                )
                mask = self._refine_agnostic_mask(
                    mask, parse_full.astype(np.uint8), keypoints, category, (w, h)
                )
                gray = Image.fromarray(
                    ((np.array(mask.convert("L")) > 127).astype(np.uint8) * 127),
                    mode="L",
                )
                return mask, gray
        except Exception as e:
            print(f"[VTON] stage=3 mask-fallback: {e}")
            arr = np.zeros((h, w), dtype=np.uint8)
            arr[h // 5: h * 3 // 5, w // 6: w * 5 // 6] = 255
            m = Image.fromarray(arr, mode="L")
            return m, m

    def _expand_to_full_upper_body(
        self,
        inpaint_mask: Image.Image,
        parse: np.ndarray,
        keypoints: dict,
        category: str,
        size: Tuple[int, int],
        sleeve_length: str = "full",
    ) -> Image.Image:
        """
        Expand white mask = torso ∪ arms up to garment sleeve length.

        Full sleeve → shoulder→wrist corridors (so short-sleeve wearers still
        get long sleeves). Short/sleeveless → only proximal arm / no arm paint.
        """
        from app.models.mask2former_parser import LIP_LABEL

        w, h = size
        cat = (category or "upper_body").strip().lower()
        sleeve = self._normalize_sleeve(sleeve_length, category)
        cutoffs = {
            "sleeveless": 0.0, "short": 0.22, "half": 0.38,
            "three_quarter": 0.62, "full": 1.0, "long": 1.0,
        }
        cutoff = cutoffs.get(sleeve, 1.0)
        white = (np.array(inpaint_mask.convert("L")) > 127).astype(np.uint8) * 255

        if cat in ("pants", "skirt", "trousers", "lower_body"):
            for lid in (
                LIP_LABEL["pants"], LIP_LABEL["skirt"], LIP_LABEL["belt"],
                LIP_LABEL["left_leg"], LIP_LABEL["right_leg"],
            ):
                white = np.maximum(white, (parse == lid).astype(np.uint8) * 255)
        else:
            for lid in (
                LIP_LABEL["upper_clothes"], LIP_LABEL["dress"], LIP_LABEL["scarf"],
            ):
                white = np.maximum(white, (parse == lid).astype(np.uint8) * 255)
            arms = (
                (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
            ).astype(np.uint8) * 255
            tubes = self._pose_arm_tubes(keypoints, size)
            arm_band = np.maximum(arms, tubes)
            if cutoff <= 0:
                # Sleeveless: do not paint arms
                pass
            elif cutoff >= 0.95:
                white = np.maximum(white, arm_band)
            else:
                # Keep only proximal portion of arm band for short/half sleeves.
                proximal = self._proximal_arm_band(arm_band, keypoints, size, cutoff)
                white = np.maximum(white, proximal)

        dilate = 25 if cutoff >= 0.95 else (15 if cutoff > 0 else 9)
        white = cv2.dilate(
            white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)), 1
        )
        white = cv2.morphologyEx(
            white,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            iterations=2,
        )
        person = (parse != LIP_LABEL["background"]).astype(np.uint8) * 255
        person = cv2.dilate(
            person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), 1
        )
        white = cv2.bitwise_and(white, person)

        # For short/sleeveless: punch distal arms back to black (protect skin).
        if 0 < cutoff < 0.95:
            distal = self._proximal_arm_band(
                ((parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])).astype(np.uint8) * 255,
                keypoints, size, cutoff, keep_distal=True,
            )
            white = cv2.bitwise_and(white, cv2.bitwise_not(distal))

        arms = (
            (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
        )
        arms_frac = float((arms & (white > 0)).sum() / arms.sum()) if arms.any() else 0.0
        print(
            f"[VTON] stage=3 sleeve={sleeve} expand white_frac={white.mean()/255:.3f} "
            f"arm_cover={arms_frac:.3f}",
            flush=True,
        )
        return Image.fromarray(white, mode="L")

    def _proximal_arm_band(
        self, arm_band: np.ndarray, keypoints: dict, size: Tuple[int, int],
        cutoff: float, keep_distal: bool = False,
    ) -> np.ndarray:
        """Keep proximal (or distal) portion of arm band along shoulder→wrist."""
        w, h = size
        out = np.zeros((h, w), dtype=np.uint8)
        kp_raw = keypoints.get("pose_keypoints_2d") if isinstance(keypoints, dict) else None
        if kp_raw is None or arm_band is None:
            return arm_band.copy() if not keep_distal else np.zeros_like(arm_band)
        kp = np.array(kp_raw, dtype=np.float32).reshape(-1, 2).copy()
        if kp[:, 0].max() <= 400 and kp[:, 1].max() <= 530 and (w > 500 or h > 600):
            kp[:, 0] *= w / 384.0
            kp[:, 1] *= h / 512.0
        pairs = ((5, 9), (2, 4)) if len(kp) > 10 else ((5, 9), (6, 10))
        # OpenPose body: 2=RShoulder 3=RElbow 4=RWrist 5=LShoulder 6=LElbow 7=LWrist
        # DWPose/COCO often: 5=LShoulder 6=RShoulder 9=LWrist 10=RWrist
        if len(kp) > 10:
            pairs = ((5, 9), (6, 10))
        ys, xs = np.where(arm_band > 0)
        if len(xs) == 0:
            return out
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        keep = np.zeros(len(xs), dtype=bool)
        for sh_i, wr_i in pairs:
            if sh_i >= len(kp) or wr_i >= len(kp):
                continue
            if kp[sh_i, 0] <= 1 or kp[wr_i, 0] <= 1:
                continue
            shoulder, wrist = kp[sh_i], kp[wr_i]
            vec = wrist - shoulder
            denom = float(np.dot(vec, vec))
            if denom < 1:
                continue
            t = np.sum((pts - shoulder[None, :]) * vec[None, :], axis=1) / denom
            keep |= (t > cutoff) if keep_distal else (t <= cutoff)
        out[ys[keep], xs[keep]] = 255
        return out

    @staticmethod
    def _pose_arm_tubes(keypoints: dict, size: Tuple[int, int]) -> np.ndarray:
        w, h = size
        canvas = np.zeros((h, w), dtype=np.uint8)
        kp_raw = keypoints.get("pose_keypoints_2d") if isinstance(keypoints, dict) else None
        if kp_raw is None:
            return canvas
        kp = np.array(kp_raw, dtype=np.float32).reshape(-1, 2).copy()
        if kp[:, 0].max() <= 400 and kp[:, 1].max() <= 530 and (w > 500 or h > 600):
            kp[:, 0] *= w / 384.0
            kp[:, 1] *= h / 512.0

        def _valid(i: int) -> bool:
            return i < len(kp) and kp[i, 0] > 1 and kp[i, 1] > 1

        thick = max(42, int(0.09 * w))
        for sh, el, wr in ((2, 3, 4), (5, 6, 7)):
            if not (_valid(sh) and _valid(el)):
                continue
            pa = (int(round(kp[sh, 0])), int(round(kp[sh, 1])))
            pb = (int(round(kp[el, 0])), int(round(kp[el, 1])))
            cv2.line(canvas, pa, pb, 255, thick, cv2.LINE_AA)
            if _valid(wr):
                pc = (int(round(kp[wr, 0])), int(round(kp[wr, 1])))
                cv2.line(canvas, pb, pc, 255, thick, cv2.LINE_AA)
                # slight extend past wrist for cuff room
                end = kp[el] + 1.25 * (kp[wr] - kp[el])
                pe = (int(round(end[0])), int(round(end[1])))
                cv2.line(canvas, pc, pe, 255, max(28, thick - 10), cv2.LINE_AA)
        return canvas

    def _punch_occlusion_from_inpaint(
        self,
        inpaint_mask: Image.Image,
        parse: np.ndarray,
        keypoints: dict,
        category: str,
        size: Tuple[int, int],
        person_rgb: Optional[np.ndarray] = None,
        hands_only: bool = True,
    ) -> Image.Image:
        """
        Black-out hand tips / bag / phone / face — preserve sleeve corridors WHITE.

        When hands_only=True (default), do NOT punch full intervening forearms
        (that previously left only ~20% arm cover → half-sleeve lock-in).
        """
        from app.models.mask2former_parser import LIP_LABEL

        w, h = size
        white = (np.array(inpaint_mask.convert("L")) > 127).astype(np.uint8) * 255

        bag = (parse == LIP_LABEL["bag"]).astype(np.uint8) * 255
        head = (
            (parse == LIP_LABEL["hat"])
            | (parse == LIP_LABEL["hair"])
            | (parse == LIP_LABEL["sunglasses"])
            | (parse == LIP_LABEL["head"])
        ).astype(np.uint8) * 255

        # Hand tips only (wrist disks + eroded tips) — keep arms regeneratable
        occlude = self._wrist_occlusion_disks(keypoints, size)
        arms = (
            (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
        ).astype(np.uint8) * 255
        if arms.max() > 0:
            tip = cv2.erode(
                arms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)), 4
            )
            occlude = np.maximum(occlude, tip)

        if not hands_only:
            # Legacy: punch limbs overlapping clothes (hurts full-sleeve — avoid by default)
            clothes = (
                (parse == LIP_LABEL["upper_clothes"])
                | (parse == LIP_LABEL["dress"])
                | (parse == LIP_LABEL["pants"])
            ).astype(np.uint8) * 255
            clothes_near = cv2.dilate(
                clothes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), 1
            )
            intervening = cv2.bitwise_and(arms, clothes_near)
            occlude = np.maximum(occlude, intervening)

        occlude = np.maximum(occlude, bag)
        occlude = np.maximum(occlude, head)

        upper = (
            (parse == LIP_LABEL["upper_clothes"])
            | (parse == LIP_LABEL["dress"])
            | (parse == LIP_LABEL["scarf"])
        ).astype(np.uint8) * 255
        upper_near = cv2.dilate(
            upper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), 1
        )

        if person_rgb is not None:
            held = self._detect_held_objects(person_rgb, parse, upper_near, white)
            if held.max() > 0:
                occlude = np.maximum(occlude, held)
                print(
                    f"[VTON] stage=3 punched held-object px={(held > 0).sum()}",
                    flush=True,
                )

        occlude = cv2.dilate(
            occlude, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), 1
        )
        punched = int((occlude > 0).sum())
        if punched > 0:
            white[occlude > 0] = 0
            print(
                f"[VTON] stage=3 occlusion punch px={punched} "
                f"(hands/phone/face; arms kept for sleeves)",
                flush=True,
            )

        return Image.fromarray(white, mode="L")

    def _refine_agnostic_mask(
        self,
        inpaint_mask: Image.Image,
        parse: np.ndarray,
        keypoints: dict,
        category: str,
        size: Tuple[int, int],
    ) -> Image.Image:
        """
        Dilate garment mask (~17px) for IDM blend room, soft-edge cleanup,
        then STRICTLY subtract face / hair / hands (always black).
        Neck is intentionally NOT excluded — the target garment owns the neckline.
        """
        from app.models.mask2former_parser import LIP_LABEL

        w, h = size
        white = (np.array(inpaint_mask.convert("L")) > 127).astype(np.uint8) * 255

        # Morphological dilation ~20–25 px (after expand already dilated; light top-up)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        white = cv2.dilate(white, k_dil, iterations=1)
        white = cv2.morphologyEx(
            white,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=2,
        )

        # Soft edges: blur then re-binarize at low threshold (smooth contour, still IDM-safe 0/255)
        soft = cv2.GaussianBlur(white, (0, 0), sigmaX=6.0)
        white = (soft > 64).astype(np.uint8) * 255

        # Strict identity exclusion (filled black) — face/hair/hands only.
        # Do NOT protect neck: preserving it leaves the old collar/ghost neck.
        identity = np.zeros((h, w), dtype=np.uint8)
        for lid in (
            LIP_LABEL["hat"],
            LIP_LABEL["hair"],
            LIP_LABEL["sunglasses"],
            LIP_LABEL["head"],
        ):
            identity = np.maximum(identity, (parse == lid).astype(np.uint8) * 255)

        # Hands: wrist disks + heavily eroded arm tips
        hands = self._wrist_occlusion_disks(keypoints, size)
        arms = (
            (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
        ).astype(np.uint8) * 255
        if arms.max() > 0:
            tip = cv2.erode(
                arms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), 3
            )
            hands = np.maximum(hands, tip)
        identity = np.maximum(identity, hands)

        if identity.max() > 0:
            identity = cv2.dilate(
                identity, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), 1
            )
            white[identity > 0] = 0
            print(
                f"[VTON] stage=3 identity exclude px={(identity > 0).sum()} "
                f"(face/hair/hands; neck editable)",
                flush=True,
            )

        return Image.fromarray(white, mode="L")

    @staticmethod
    def _wrist_occlusion_disks(keypoints: dict, size: Tuple[int, int]) -> np.ndarray:
        w, h = size
        canvas = np.zeros((h, w), dtype=np.uint8)
        kp_raw = keypoints.get("pose_keypoints_2d") if isinstance(keypoints, dict) else None
        if kp_raw is None:
            return canvas
        kp = np.array(kp_raw, dtype=np.float32).reshape(-1, 2).copy()
        if kp[:, 0].max() <= 400 and kp[:, 1].max() <= 530 and (w > 500 or h > 600):
            kp[:, 0] *= w / 384.0
            kp[:, 1] *= h / 512.0
        r = max(18, int(0.045 * w))
        for wi in (4, 7):
            if wi < len(kp) and kp[wi, 0] > 1 and kp[wi, 1] > 1:
                cx, cy = int(round(kp[wi, 0])), int(round(kp[wi, 1]))
                cv2.circle(canvas, (cx, cy), r, 255, -1, cv2.LINE_AA)
        return canvas

    @staticmethod
    def _shoulder_sleeve_cores(keypoints: dict, size: Tuple[int, int]) -> np.ndarray:
        w, h = size
        canvas = np.zeros((h, w), dtype=np.uint8)
        kp_raw = keypoints.get("pose_keypoints_2d") if isinstance(keypoints, dict) else None
        if kp_raw is None:
            return canvas
        kp = np.array(kp_raw, dtype=np.float32).reshape(-1, 2).copy()
        if kp[:, 0].max() <= 400 and kp[:, 1].max() <= 530 and (w > 500 or h > 600):
            kp[:, 0] *= w / 384.0
            kp[:, 1] *= h / 512.0
        r = max(22, int(0.055 * w))
        for si in (2, 5):
            if si < len(kp) and kp[si, 0] > 1 and kp[si, 1] > 1:
                cx, cy = int(round(kp[si, 0])), int(round(kp[si, 1]))
                cv2.circle(canvas, (cx, cy), r, 255, -1, cv2.LINE_AA)
        return canvas

    @staticmethod
    def _detect_held_objects(
        person_rgb: np.ndarray,
        parse: np.ndarray,
        torso_near: np.ndarray,
        white_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Phone / held props: dark non-skin blobs near hands/arms on the chest.
        Scoped tightly — dark pants/shadows must not wipe the garment mask.
        """
        from app.models.mask2former_parser import LIP_LABEL

        h, w = white_mask.shape[:2]
        rgb = person_rgb
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)

        gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        ycrcb = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2YCrCb)
        cr, cb = ycrcb[..., 1], ycrcb[..., 2]
        skin = (cr > 133) & (cr < 173) & (cb > 77) & (cb < 127)
        head = (
            (parse == LIP_LABEL["hat"])
            | (parse == LIP_LABEL["hair"])
            | (parse == LIP_LABEL["head"])
        )
        arms = (
            (parse == LIP_LABEL["left_arm"]) | (parse == LIP_LABEL["right_arm"])
        ).astype(np.uint8) * 255
        # Only chest-level upper garment (exclude pants so jeans aren't punched)
        upper = (
            (parse == LIP_LABEL["upper_clothes"])
            | (parse == LIP_LABEL["dress"])
            | (parse == LIP_LABEL["scarf"])
            | (parse == LIP_LABEL["neck"])
        ).astype(np.uint8) * 255
        upper_near = cv2.dilate(
            upper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), 1
        )
        near_hands = cv2.dilate(
            arms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)), 1
        )

        dark = gray < 45
        candidate = (
            dark
            & (~skin)
            & (upper_near > 0)
            & (near_hands > 0)
            & (white_mask > 0)
            & (~head)
        ).astype(np.uint8) * 255

        if candidate.max() == 0:
            return candidate

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, k, iterations=1)
        candidate = cv2.dilate(candidate, k, iterations=2)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
        out = np.zeros_like(candidate)
        min_area = max(60, int(0.00025 * h * w))
        max_area = int(0.025 * h * w)  # phone-sized, not whole torso
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                out[labels == i] = 255
        return out

    @staticmethod
    def _hard_resize_mask(
        mask: Image.Image,
        size: Tuple[int, int],
        gray_value: int = 255,
    ) -> Image.Image:
        """Nearest upsample + light morph cleanup; re-binarize to crisp edges."""
        arr = np.array(mask.convert("L"), dtype=np.uint8)
        up = cv2.resize(arr, size, interpolation=cv2.INTER_NEAREST)
        binary = (up > 64).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=1)
        # Tiny blur then hard threshold — anti-aliases without soft mid-grays
        soft = cv2.GaussianBlur(binary, (0, 0), sigmaX=0.8)
        binary = (soft > 127).astype(np.uint8)
        out = (binary * int(np.clip(gray_value, 0, 255))).astype(np.uint8)
        return Image.fromarray(out, mode="L")

    def _run_densepose(self, image: Image.Image) -> Image.Image:
        if self._densepose_args is None:
            return Image.new("RGB", image.size, (128, 128, 128))

        try:
            _ensure_vendor_path()
            with _vendor_cwd():
                from detectron2.data.detection_utils import convert_PIL_to_numpy, _apply_exif_orientation

                human_arg = _apply_exif_orientation(image)
                human_arg = convert_PIL_to_numpy(human_arg, format="BGR")
                pose_img = self._densepose_args.func(self._densepose_args, human_arg)
                pose_img = pose_img[:, :, ::-1]
                return Image.fromarray(pose_img)
        except Exception as e:
            print(f"[VTON] DensePose error: {e}")
            return Image.new("RGB", image.size, (128, 128, 128))

    @staticmethod
    def _is_blank_pose(image: Image.Image) -> bool:
        arr = np.array(image.convert("RGB"))
        # Flat gray (or nearly) → pose conditioning is useless
        return float(arr.std()) < 2.0

    @staticmethod
    def _parse_as_densepose_proxy(controlnet_mask: Image.Image, size: tuple) -> Image.Image:
        """
        Colorize LIP labels into a DensePose-like body map so IDM still gets
        structural pose cues when Detectron2 DensePose cannot load.
        """
        w, h = size
        parse = np.array(controlnet_mask.resize((w, h), Image.NEAREST))
        if parse.ndim == 3:
            parse = parse[..., 0]
        # Distinct saturated colors per body part (similar spirit to DensePose viz)
        palette = {
            0: (0, 0, 0),
            1: (255, 0, 0),
            2: (255, 85, 0),
            3: (255, 170, 0),
            4: (255, 255, 0),
            5: (170, 255, 0),
            6: (85, 255, 0),
            7: (0, 255, 0),
            8: (0, 255, 85),
            9: (0, 255, 170),
            10: (0, 255, 255),
            11: (0, 170, 255),
            12: (0, 85, 255),
            13: (0, 0, 255),
            14: (85, 0, 255),
            15: (170, 0, 255),
            16: (255, 0, 255),
            17: (255, 0, 170),
            18: (255, 0, 85),
        }
        out = np.zeros((h, w, 3), dtype=np.uint8)
        for lid, color in palette.items():
            out[parse == lid] = color
        return Image.fromarray(out)

    @property
    def pulid_encoder(self) -> PuLIDIdentityEncoder:
        return self.pulid

    def cleanup(self):
        self.dwpose.cleanup()
        self.mask_parser.cleanup()
        self.hair_matting.cleanup()
        self.pulid.cleanup()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
