"""Stage 3: Smart Dynamic Mask Generator

Editable region follows the *garment* sleeve length — not the person's current
clothing. Full-sleeve garment → paint over exposed arms too.
"""
import cv2
import numpy as np
import os

from config import PROTECTED_LABELS, HIGH_NECK_TYPES
from utils import log, save_image, morphological_smooth, ensure_dir


class SmartMaskGenerator:
    """Core intelligence that generates precise inpaint masks."""
    def __init__(self):
        # Exact-edge mode avoids shape-growing post-processing
        self.exact_edges = True
        self.blur_radius = 15
        # An image-only object heuristic can easily mistake a printed graphic,
        # fold, or shadow for a phone. Keep it opt-in until a detector is used.
        self.enable_object_protection = False
        # Proximal fraction of shoulder→wrist that is EDITABLE for this sleeve.
        self.arm_cutoff_ratios = {
            'sleeveless': 0.0, 'short': 0.22, 'half': 0.38,
            'three_quarter': 0.62, 'full': 1.0, 'long': 1.0, 'unknown': 0.22
        }
        self.lower_categories = {"pants", "trousers", "jeans", "shorts", "skirt", "lower_body", "bottom"}
        self.outerwear = {"jacket", "coat", "hoodie", "sweater"}

    def _normalize_attrs(self, garment_attrs):
        if isinstance(garment_attrs, np.ndarray):
            garment_attrs = garment_attrs.item() if garment_attrs.ndim == 0 else None
        attrs = dict(garment_attrs or {})
        category = (attrs.get("category") or "unknown").lower().strip()
        sleeve = (attrs.get("sleeve") or "unknown").lower().strip()
        neck = (attrs.get("neck") or "unknown").lower().strip()
        length = (attrs.get("length") or "unknown").lower().strip()
        if sleeve in {"", "unknown", "none"}:
            sleeve = "full" if category in self.outerwear else "short"
        if sleeve == "long":
            sleeve = "full"
        # NEVER override a detected garment neck (round/v_neck/…) with "high".
        # Only fill unknown necks for outerwear when the product gave no signal.
        if category in self.outerwear and neck in {"", "unknown", "none"}:
            neck = "round"  # safe open default; geometry/Florence should override
        # Jackets/coats on a short tee look "tiny" unless the editable hem
        # reaches hip — force a realistic length prior for outerwear.
        if category in self.outerwear and length in {"", "unknown", "none", "crop", "waist"}:
            length = "hip"
        attrs["category"] = category
        attrs["sleeve"] = sleeve
        attrs["neck"] = neck
        attrs["length"] = length
        return attrs

    def _is_high_neck(self, attrs):
        neck = attrs.get("neck", "unknown")
        category = attrs.get("category", "unknown")
        if neck in HIGH_NECK_TYPES:
            return True
        if category in self.outerwear:
            return neck not in {"v_neck", "scoop", "boat"}
        return False

    def _arm_cutoff(self, attrs):
        sleeve = attrs.get("sleeve", "unknown")
        if sleeve in self.arm_cutoff_ratios:
            return self.arm_cutoff_ratios[sleeve]
        if attrs.get("category") in self.outerwear:
            return 1.0
        return self.arm_cutoff_ratios["unknown"]

    def _category_forbidden_mask(self, parse_map, category, shape):
        """Body zones this garment category must NEVER edit.

        Upper garments cannot touch legs/pants/skirt/shoes; lower garments
        cannot touch torso clothes/arms. Dresses and jumpsuits span both, so
        nothing is forbidden for them.
        """
        h, w = shape
        forbidden = np.zeros((h, w), dtype=np.uint8)
        if category in {"dress", "jumpsuit"}:
            return forbidden
        if category in self.lower_categories:
            zone_labels = [5, 7, 14, 15]      # upper_clothes, coat, arms
        else:
            zone_labels = [9, 12, 16, 17, 18, 19]  # pants, skirt, legs, shoes
        for label in zone_labels:
            forbidden = cv2.bitwise_or(
                forbidden, ((parse_map == label).astype(np.uint8) * 255)
            )
        # Leave a waist/hem fringe so the new garment can cover the seam.
        # Outerwear sits over the waistband — erode pants more aggressively.
        if np.count_nonzero(forbidden) > 0:
            k = 21 if category in self.outerwear else 7
            forbidden = cv2.erode(
                forbidden, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), 1
            )
        return forbidden

    def generate(self, person_results, garment_results):
        log("\n" + "="*60)
        log("STAGE 3: Smart Mask Generation")
        log("="*60)
        image = person_results["image"]
        h, w = image.shape[:2]
        parse_map = person_results["parse_map"]
        keypoints = person_results["keypoints"]
        face_data = person_results["face"]
        hair_mask = person_results["hair_mask"]
        hands_data = person_results["hands"]
        garment_attrs = self._normalize_attrs(garment_results.get("attributes"))
        cutoff = self._arm_cutoff(garment_attrs)
        high_neck = self._is_high_neck(garment_attrs)
        log(
            f"  Rules → category={garment_attrs['category']} sleeve={garment_attrs['sleeve']} "
            f"neck={garment_attrs['neck']} length={garment_attrs.get('length')} "
            f"arm_cutoff={cutoff:.2f} high_neck={high_neck}"
        )

        # Person silhouette guardrail: keep masks strictly on the parsed person region
        body_mask = (parse_map != 0).astype(np.uint8) * 255

        protected_mask = np.zeros((h, w), dtype=np.uint8)
        editable_mask = np.zeros((h, w), dtype=np.uint8)
        garment_region_mask = np.zeros((h, w), dtype=np.uint8)
        log("\n[1/4] Building PROTECTED regions...")
        protected_mask = self._build_protected_mask(image, parse_map, face_data, hair_mask, hands_data, keypoints, garment_attrs, (h, w))
        protected_mask = cv2.bitwise_and(protected_mask, body_mask)
        log(f"  Protected area: {np.sum(protected_mask > 0) / (h*w) * 100:.1f}%")
        log("\n[2/4] Building GARMENT REGION...")
        garment_region_mask = self._build_garment_region_mask(parse_map, garment_attrs, keypoints, (h, w))
        # If the person currently wears longer sleeves than the target, those
        # distal cloth pixels must also be inpainted so IDM can reveal skin or
        # background. Bare distal arms remain protected.
        old_sleeve_clear = self._old_distal_sleeve_clear_mask(
            parse_map, keypoints, cutoff, (h, w)
        )
        garment_region_mask = cv2.bitwise_or(garment_region_mask, old_sleeve_clear)
        if garment_attrs["category"] not in self.lower_categories:
            # Neck corridor shaped like the TARGET garment neckline — never
            # preserve the person's old tee collar.
            neck_edit = self._garment_shaped_neck_mask(
                image, parse_map, face_data, keypoints, garment_attrs, (h, w)
            )
            face_core = (parse_map == 13).astype(np.uint8) * 255
            if face_data and face_data.get("face_mask") is not None:
                fm = face_data["face_mask"]
                if fm.shape[:2] == (h, w):
                    face_core = cv2.bitwise_or(
                        face_core, ((fm > 0).astype(np.uint8) * 255)
                    )
            neck_edit = cv2.bitwise_and(neck_edit, cv2.bitwise_not(face_core))
            garment_region_mask = cv2.bitwise_or(garment_region_mask, neck_edit)
            protected_mask = cv2.bitwise_and(
                protected_mask, cv2.bitwise_not(neck_edit)
            )
            log(
                f"  Neck: garment-shaped EDITABLE "
                f"type={garment_attrs['neck']} "
                f"({np.sum(neck_edit > 0) / (h * w) * 100:.1f}% of frame)"
            )
        garment_region_mask = cv2.bitwise_and(garment_region_mask, body_mask)
        # Dilate garment ~4–5px so editable engulfs SCHP's missed fabric ring (ghost fix).
        garment_region_mask = cv2.dilate(
            garment_region_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), 1
        )
        garment_region_mask = cv2.morphologyEx(
            garment_region_mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1,
        )
        # Collar transition only: do not use the complete garment edge here.
        # The old implementation included arm/sleeve edges, which silently
        # reopened distal arms after the sleeve cutoff had protected them.
        edges = cv2.Canny(garment_region_mask, 50, 150)
        transition = cv2.dilate(edges, np.ones((11, 11), np.uint8), iterations=1)
        collar_roi = np.zeros((h, w), dtype=np.uint8)
        if keypoints is not None and len(keypoints) >= 7:
            ls, rs = keypoints[5], keypoints[6]
            if ls[0] > 0 and rs[0] > 0 and ls[1] > 0 and rs[1] > 0:
                shoulder_span = max(12, int(abs(float(rs[0]) - float(ls[0]))))
                x1 = max(0, int(min(ls[0], rs[0]) - shoulder_span * 0.15))
                x2 = min(w, int(max(ls[0], rs[0]) + shoulder_span * 0.15))
                y1 = max(0, int(min(ls[1], rs[1]) - shoulder_span * 0.75))
                y2 = min(h, int(max(ls[1], rs[1]) + shoulder_span * 0.12))
                collar_roi[y1:y2, x1:x2] = 255
        if not np.any(collar_roi):
            # Conservative fallback: center upper torso, never lateral arms.
            collar_roi[: max(1, h // 2), w // 4 : (3 * w) // 4] = 255
        transition = cv2.bitwise_and(transition, collar_roi)
        garment_region_mask = cv2.bitwise_or(garment_region_mask, transition)
        garment_region_mask = cv2.bitwise_and(garment_region_mask, body_mask)

        # HARD category restriction: an upper-body garment must never edit
        # legs/pants/skirt pixels and a lower-body garment must never edit
        # torso/arm pixels — regardless of dilation or transition bands.
        forbidden_zone = self._category_forbidden_mask(
            parse_map, garment_attrs["category"], (h, w)
        )
        if np.count_nonzero(forbidden_zone) > 0:
            garment_region_mask = cv2.bitwise_and(
                garment_region_mask, cv2.bitwise_not(forbidden_zone)
            )
            log(
                f"  Category restriction ({garment_attrs['category']}): "
                f"{np.sum(forbidden_zone > 0) / (h*w) * 100:.1f}% of frame locked"
            )
        log(f"  Garment region: {np.sum(garment_region_mask > 0) / (h*w) * 100:.1f}%")

        # Atomic tight hand hull from Stage-1 (MediaPipe) — one unit, no forearm pad.
        # Do NOT subtract clothes: fingers over a shirt are labeled upper_clothes by
        # parsers and carving them out shreds the atomic hull (finger artifacts).
        tight_hand_mask = np.zeros((h, w), dtype=np.uint8)
        for hand_mask in (hands_data or {}).get("masks", {}).values():
            if hand_mask is not None and hand_mask.shape[:2] == (h, w):
                tight_hand_mask = cv2.bitwise_or(
                    tight_hand_mask, ((hand_mask > 0).astype(np.uint8) * 255)
                )
        if np.count_nonzero(tight_hand_mask) > 0:
            tight_hand_mask = cv2.morphologyEx(
                tight_hand_mask, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1,
            )
            # Landmarks sit inside the silhouette — +1px covers fingertip flesh.
            # Anything wider drags old-garment pixels back in around tight
            # finger gaps (the "finger bleed" artifact).
            tight_hand_mask = cv2.dilate(
                tight_hand_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1
            )
        clothes = ((parse_map == 5) | (parse_map == 6) | (parse_map == 7)).astype(np.uint8) * 255
        # Collar override: never let face/neck protect eat the garment transition band.
        protected_mask = cv2.bitwise_and(protected_mask, cv2.bitwise_not(transition))
        protected_mask = cv2.bitwise_or(protected_mask, tight_hand_mask)

        log("\n[3/4] Building EDITABLE mask...")
        editable_mask = cv2.bitwise_and(garment_region_mask, cv2.bitwise_not(protected_mask))
        log("\n[4/4] Refining mask edges...")
        if self.exact_edges:
            editable_mask = ((editable_mask > 0).astype(np.uint8) * 255)
            protected_mask = ((protected_mask > 0).astype(np.uint8) * 255)
        else:
            editable_mask = morphological_smooth(editable_mask, blur_radius=self.blur_radius)
            protected_mask = morphological_smooth(protected_mask, blur_radius=7)
        # After smooth: re-assert atomic hands + no clothes-as-protect.
        protected_mask = cv2.bitwise_and(protected_mask, cv2.bitwise_not(clothes))
        protected_mask = cv2.bitwise_or(protected_mask, tight_hand_mask)
        editable_mask = cv2.bitwise_and(editable_mask, garment_region_mask)
        editable_mask = cv2.bitwise_and(editable_mask, cv2.bitwise_not(protected_mask))
        if np.sum(editable_mask > 0) < 1000:
            log("WARNING: Editable mask too small, applying parse-label fallback")
            fallback_labels = [5, 6, 7, 9, 10, 12]
            fallback = np.zeros((h, w), dtype=np.uint8)
            for lbl in fallback_labels:
                fallback = cv2.bitwise_or(fallback, ((parse_map == lbl).astype(np.uint8) * 255))
            if cutoff >= 0.95:
                fallback = cv2.bitwise_or(
                    fallback, ((parse_map == 14) | (parse_map == 15)).astype(np.uint8) * 255
                )
            editable_mask = cv2.bitwise_and(fallback, cv2.bitwise_not(protected_mask))
            editable_mask = cv2.bitwise_and(editable_mask, body_mask)
            log(f"Fallback editable pixels: {np.sum(editable_mask > 0)}")
        editable_mask = cv2.bitwise_and(editable_mask, body_mask)

        object_protection_mask = (
            self._phone_like_object_mask(image, editable_mask, hands_data, keypoints)
            if self.enable_object_protection
            else np.zeros_like(editable_mask)
        )
        editable_mask = cv2.bitwise_and(
            editable_mask, cv2.bitwise_not(object_protection_mask)
        )

        final_mask = self._refine_editable_mask(editable_mask)
        final_mask = cv2.bitwise_and(final_mask, garment_region_mask)
        final_mask = cv2.bitwise_and(final_mask, body_mask)
        final_mask = cv2.bitwise_and(final_mask, cv2.bitwise_not(protected_mask))
        final_mask = cv2.bitwise_and(final_mask, cv2.bitwise_not(object_protection_mask))
        final_mask = cv2.bitwise_and(final_mask, cv2.bitwise_not(tight_hand_mask))
        # Re-assert the category restriction after every refinement step.
        if np.count_nonzero(forbidden_zone) > 0:
            final_mask = cv2.bitwise_and(final_mask, cv2.bitwise_not(forbidden_zone))
            editable_mask = cv2.bitwise_and(
                editable_mask, cv2.bitwise_not(forbidden_zone)
            )
            protected_mask = cv2.bitwise_or(protected_mask, forbidden_zone)
        protected_mask = cv2.bitwise_or(protected_mask, tight_hand_mask)
        editable_mask = final_mask.copy()

        # Export the sleeve-specific distal arm protection so the bridge can
        # re-assert it after resize/dilation. Otherwise Stage 3b can turn a
        # correct short/half-sleeve mask back into a full-arm IDM mask.
        distal_arm_protect = np.zeros((h, w), dtype=np.uint8)
        for side, label in (("left", 14), ("right", 15)):
            arm = (parse_map == label).astype(np.uint8) * 255
            distal_arm_protect = cv2.bitwise_or(
                distal_arm_protect,
                self._protected_arm_segment(arm, keypoints, side, cutoff, (h, w)),
            )
        distal_arm_protect = cv2.bitwise_or(distal_arm_protect, tight_hand_mask)

        composite_mask = np.zeros((h, w, 3), dtype=np.uint8)
        composite_mask[protected_mask > 0] = [0, 255, 0]
        composite_mask[editable_mask > 0] = [255, 0, 0]
        composite_mask[object_protection_mask > 0] = [0, 255, 255]
        composite_mask[tight_hand_mask > 0] = [0, 255, 255]

        results = {
            "protected_mask": protected_mask, "editable_mask": editable_mask,
            "garment_region_mask": garment_region_mask, "composite_mask": composite_mask,
            "object_protection_mask": object_protection_mask,
            "tight_hand_mask": tight_hand_mask,
            "distal_arm_protect": distal_arm_protect,
            "final_mask": final_mask, "image_shape": (h, w), "garment_attrs": garment_attrs,
            "protected_labels": PROTECTED_LABELS,
            "stats": {
                "protected_pct": round(np.sum(protected_mask > 0) / (h*w) * 100, 2),
                "editable_pct": round(np.sum(editable_mask > 0) / (h*w) * 100, 2),
                "garment_region_pct": round(np.sum(garment_region_mask > 0) / (h*w) * 100, 2),
                "object_protection_pct": round(np.sum(object_protection_mask > 0) / (h*w) * 100, 2),
                "tight_hand_pct": round(np.sum(tight_hand_mask > 0) / (h*w) * 100, 2),
                "final_mask_pct": round(np.sum(final_mask > 0) / (h*w) * 100, 2),
            }
        }
        log("\n" + "="*60)
        log("Mask Generation Complete!")
        log(f"  Protected: {results['stats']['protected_pct']}%")
        log(f"  Editable:  {results['stats']['editable_pct']}%")
        log(f"  Garment Region: {results['stats']['garment_region_pct']}%")
        log(f"  Object Protection: {results['stats']['object_protection_pct']}%")
        log(f"  Final Mask: {results['stats']['final_mask_pct']}%")
        log("="*60)
        return results

    def _build_protected_mask(self, image, parse_map, face_data, hair_mask, hands_data, keypoints, garment_attrs, shape):
        h, w = shape
        protected = np.zeros((h, w), dtype=np.uint8)
        category = (garment_attrs or {}).get("category", "unknown")
        cutoff_ratio = self._arm_cutoff(garment_attrs)
        face_mask = face_data.get("face_mask") if face_data else None
        if face_mask is not None:
            # Clip below chin so collar fabric isn't locked as protected.
            eroded = face_mask.copy()
            bbox = face_data.get("bbox", [0, 0, 0, 0])
            chin_y = int(bbox[3]) if bbox and len(bbox) >= 4 else 0
            if chin_y > 0:
                eroded[chin_y + max(2, h // 100):, :] = 0
            protected = cv2.bitwise_or(protected, eroded)
        if hair_mask is not None:
            protected = cv2.bitwise_or(protected, hair_mask)
        # Atomic hands only (tight hull from Stage-1). No SCHP forearm / wrist disks.
        # Keep full MediaPipe hull even where it overlaps upper_clothes (phone selfie).
        hand_keep = np.zeros((h, w), dtype=np.uint8)
        for hand_mask in (hands_data or {}).get("masks", {}).values():
            if hand_mask is None or hand_mask.shape[:2] != (h, w):
                continue
            hand_keep = cv2.bitwise_or(hand_keep, ((hand_mask > 0).astype(np.uint8) * 255))
        protected = cv2.bitwise_or(protected, hand_keep)
        left_arm = (parse_map == 14).astype(np.uint8) * 255
        right_arm = (parse_map == 15).astype(np.uint8) * 255
        left_arm = self._protected_arm_segment(left_arm, keypoints, "left", cutoff_ratio, shape)
        right_arm = self._protected_arm_segment(right_arm, keypoints, "right", cutoff_ratio, shape)
        protected = cv2.bitwise_or(protected, left_arm)
        protected = cv2.bitwise_or(protected, right_arm)
        schp_face = (parse_map == 13).astype(np.uint8) * 255
        protected = cv2.bitwise_or(protected, schp_face)
        schp_hair = (parse_map == 2).astype(np.uint8) * 255
        protected = cv2.bitwise_or(protected, schp_hair)
        # The TARGET garment, not the old garment/skin parse, defines the
        # neckline. Protecting the old neck contour leaves ghost collars and
        # prevents V-necks, polos and high-neck garments from changing shape.
        # (Lower-body garments never touch the neck via category restriction.)
        log("  Neck: EDITABLE (target garment defines neckline)")
        for label_idx in [1, 4]:
            region = (parse_map == label_idx).astype(np.uint8) * 255
            protected = cv2.bitwise_or(protected, region)
        # Legs/shoes only for lower/full-body garments (avoid stray green on jeans).
        if category in self.lower_categories or category in {"dress", "jumpsuit"}:
            for label_idx in [16, 17, 18, 19]:
                region = (parse_map == label_idx).astype(np.uint8) * 255
                protected = cv2.bitwise_or(protected, region)
        return ((protected > 0).astype(np.uint8) * 255)

    def _build_garment_region_mask(self, parse_map, garment_attrs, keypoints, shape):
        h, w = shape
        category = (garment_attrs.get("category", "unknown") or "unknown").lower().strip()
        sleeve = garment_attrs.get("sleeve", "unknown")
        garment_region = np.zeros((h, w), dtype=np.uint8)

        if category in ["shirt", "tshirt", "top", "blouse", "sweater", "hoodie"]:
            garment_region = self._upper_body_mask(
                parse_map, sleeve, keypoints, shape, garment_attrs
            )
        elif category in ["jacket", "coat"]:
            garment_region = self._outerwear_mask(
                parse_map, sleeve, keypoints, shape, garment_attrs
            )
        elif category == "dress":
            garment_region = self._dress_mask(parse_map, sleeve, keypoints, shape)
        elif category == "jumpsuit":
            garment_region = self._jumpsuit_mask(parse_map, sleeve, keypoints, shape)
        elif category in self.lower_categories:
            garment_region = self._lower_body_mask(parse_map, shape)
        else:
            # Dynamic fallback by observed parsed-clothing distribution
            upper_pixels = int(np.sum((parse_map == 5) | (parse_map == 6) | (parse_map == 7)))
            lower_pixels = int(np.sum((parse_map == 9) | (parse_map == 10) | (parse_map == 12)))
            if lower_pixels > upper_pixels * 1.15:
                garment_region = self._lower_body_mask(parse_map, shape)
            else:
                garment_region = self._upper_body_mask(
                    parse_map, sleeve, keypoints, shape, garment_attrs
                )
        return garment_region

    def _hem_target_y(self, keypoints, shape, attrs) -> int:
        """Y coordinate the target garment hem should reach (pose-based)."""
        h, w = shape
        length = (attrs or {}).get("length", "unknown")
        category = (attrs or {}).get("category", "unknown")
        # COCO: 5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles
        shoulder_ys, hip_ys, knee_ys, ankle_ys = [], [], [], []
        if keypoints is not None and len(keypoints) >= 13:
            for i in (5, 6):
                if keypoints[i][1] > 0:
                    shoulder_ys.append(float(keypoints[i][1]))
            for i in (11, 12):
                if len(keypoints) > i and keypoints[i][1] > 0:
                    hip_ys.append(float(keypoints[i][1]))
            for i in (13, 14):
                if len(keypoints) > i and keypoints[i][1] > 0:
                    knee_ys.append(float(keypoints[i][1]))
            for i in (15, 16):
                if len(keypoints) > i and keypoints[i][1] > 0:
                    ankle_ys.append(float(keypoints[i][1]))
        if not shoulder_ys:
            return int(h * 0.62)
        shoulder_y = float(np.mean(shoulder_ys))
        hip_y = float(np.mean(hip_ys)) if hip_ys else shoulder_y + (h - shoulder_y) * 0.45
        knee_y = float(np.mean(knee_ys)) if knee_ys else hip_y + (h - hip_y) * 0.45
        ankle_y = float(np.mean(ankle_ys)) if ankle_ys else h - 1.0

        # Fraction along shoulder→hip (or beyond).
        if length == "crop":
            t, a, b = 0.35, shoulder_y, hip_y
        elif length == "waist":
            t, a, b = 0.70, shoulder_y, hip_y
        elif length in {"hip", "unknown"}:
            t, a, b = 1.05, shoulder_y, hip_y  # slightly past hip for jackets
        elif length == "knee":
            t, a, b = 0.95, shoulder_y, knee_y
        else:  # full
            t, a, b = 0.90, shoulder_y, ankle_y
        if category in self.outerwear and length in {"unknown", "waist", "crop", "hip"}:
            t, a, b = 1.08, shoulder_y, hip_y
        y = int(a + t * (b - a))
        return int(np.clip(y, int(shoulder_y) + 8, h - 1))

    def _extend_hem_to_garment_length(
        self, torso_seed, parse_map, keypoints, attrs, shape
    ):
        """Grow editable torso down to the TARGET garment hem.

        Person may wear a short tee while the product is a hip-length jacket —
        without this, IDM only paints the tee region and the try-on looks tiny.
        """
        h, w = shape
        if attrs.get("category") in self.lower_categories:
            return torso_seed
        if np.count_nonzero(torso_seed) == 0:
            return torso_seed
        target_y = self._hem_target_y(keypoints, shape, attrs)
        ys = np.where(torso_seed > 0)[0]
        if len(ys) == 0:
            return torso_seed
        current_hem = int(ys.max())
        if target_y <= current_hem + 4:
            return torso_seed

        xs = np.where(torso_seed > 0)[1]
        x1, x2 = int(xs.min()), int(xs.max())
        # Slight lateral taper toward the hips.
        mid = 0.5 * (x1 + x2)
        half = 0.5 * (x2 - x1)
        if keypoints is not None and len(keypoints) >= 13:
            hips = [keypoints[i] for i in (11, 12) if keypoints[i][0] > 0]
            if len(hips) == 2:
                mid = 0.5 * (float(hips[0][0]) + float(hips[1][0]))
                half = max(half * 0.85, 0.55 * abs(float(hips[1][0]) - float(hips[0][0])))

        extension = np.zeros((h, w), dtype=np.uint8)
        for y in range(current_hem, target_y + 1):
            t = float(y - current_hem) / max(float(target_y - current_hem), 1.0)
            hw = half * (1.0 - 0.08 * t)
            xa = int(max(0, mid - hw))
            xb = int(min(w - 1, mid + hw))
            extension[y, xa : xb + 1] = 255

        body = (parse_map != 0).astype(np.uint8) * 255
        pants = ((parse_map == 9) | (parse_map == 12)).astype(np.uint8) * 255
        if attrs.get("category") in self.outerwear:
            # Jackets sit over the waistband — don't hard-block the top of pants.
            pants = cv2.erode(
                pants, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)), 2
            )
        # Dilate person so short midriff gaps (tee → pants) stay fillable.
        k = 31 if attrs.get("category") in self.outerwear else 15
        near_body = cv2.dilate(
            body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), 1
        )
        extension = cv2.bitwise_and(extension, near_body)
        extension = cv2.bitwise_and(extension, cv2.bitwise_not(pants))
        out = cv2.bitwise_or(torso_seed, extension)
        log(
            f"  Hem extend: y {current_hem}→{target_y} "
            f"(+{np.count_nonzero(extension)} px) length={attrs.get('length')}"
        )
        return out

    def _sleeve_arm_editable(self, parse_map, sleeve, keypoints, shape):
        """Arm pixels for garment sleeve length (pose corridor fills short-sleeve gaps)."""
        h, w = shape
        cutoff = self.arm_cutoff_ratios.get(sleeve, 0.22)
        if cutoff <= 0:
            return np.zeros((h, w), dtype=np.uint8)
        # Start empty. Seeding this with both complete parse arms made every
        # sleeve type effectively full sleeve before protection was applied.
        out = np.zeros((h, w), dtype=np.uint8)
        for side in ("left", "right"):
            shoulder, wrist = self._arm_keypoints(keypoints, side)
            if shoulder is None or wrist is None:
                continue
            elbow = None
            if keypoints is not None and len(keypoints) >= 9:
                e = keypoints[7] if side == "left" else keypoints[8]
                if e[0] > 0 and e[1] > 0:
                    elbow = e.astype(np.float32)
            corridor = np.zeros((h, w), dtype=np.uint8)
            thick = max(16, int(np.linalg.norm(wrist - shoulder) * 0.26))
            if elbow is not None:
                cv2.line(corridor, (int(shoulder[0]), int(shoulder[1])), (int(elbow[0]), int(elbow[1])), 255, thick)
                cv2.line(corridor, (int(elbow[0]), int(elbow[1])), (int(wrist[0]), int(wrist[1])), 255, thick)
            else:
                cv2.line(corridor, (int(shoulder[0]), int(shoulder[1])), (int(wrist[0]), int(wrist[1])), 255, thick)
            corridor = self._segment_arm_by_ratio(
                corridor, shoulder, wrist, cutoff, keep_distal=False
            )
            support = ((parse_map != 0) | (parse_map == 5) | (parse_map == 7) | (parse_map == 14) | (parse_map == 15)).astype(np.uint8) * 255
            support = cv2.dilate(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            corridor = cv2.bitwise_and(corridor, support)
            if cutoff < 1.0:
                arm = (parse_map == (14 if side == "left" else 15)).astype(np.uint8) * 255
                out = cv2.bitwise_or(out, self._cutoff_arm(arm, keypoints, side, cutoff, shape))
            out = cv2.bitwise_or(out, corridor)
        return ((out > 0).astype(np.uint8) * 255)

    def _upper_body_mask(self, parse_map, sleeve, keypoints, shape, garment_attrs=None):
        h, w = shape
        garment_attrs = garment_attrs or {}
        upper_clothes = (parse_map == 5).astype(np.uint8) * 255
        dress_region = (parse_map == 6).astype(np.uint8) * 255
        coat_region = (parse_map == 7).astype(np.uint8) * 255
        torso_seed = cv2.bitwise_or(upper_clothes, cv2.bitwise_or(dress_region, coat_region))
        # Slight expand so shoulder/collar pixels aren't left unmapped.
        torso_seed = cv2.dilate(torso_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), 1)
        torso_seed = self._extend_hem_to_garment_length(
            torso_seed, parse_map, keypoints, garment_attrs, shape
        )
        mask = cv2.bitwise_or(torso_seed, self._sleeve_arm_editable(parse_map, sleeve, keypoints, shape))
        mask = self._retain_connected_garment_components(mask, torso_seed, keypoints, shape)
        return ((mask > 0).astype(np.uint8) * 255)

    def _old_distal_sleeve_clear_mask(self, parse_map, keypoints, cutoff, shape):
        """Old cloth beyond the target sleeve end that IDM must erase."""
        h, w = shape
        if cutoff >= 1.0:
            return np.zeros((h, w), dtype=np.uint8)
        old_cloth = (
            (parse_map == 5) | (parse_map == 6) | (parse_map == 7)
        ).astype(np.uint8) * 255
        clear = np.zeros((h, w), dtype=np.uint8)
        for side in ("left", "right"):
            shoulder, wrist = self._arm_keypoints(keypoints, side)
            if shoulder is None or wrist is None:
                continue
            corridor = np.zeros((h, w), dtype=np.uint8)
            elbow = None
            if keypoints is not None and len(keypoints) >= 9:
                candidate = keypoints[7] if side == "left" else keypoints[8]
                if candidate[0] > 0 and candidate[1] > 0:
                    elbow = candidate.astype(np.float32)
            thickness = max(18, int(np.linalg.norm(wrist - shoulder) * 0.34))
            points = [shoulder, wrist] if elbow is None else [shoulder, elbow, wrist]
            for start, end in zip(points[:-1], points[1:]):
                cv2.line(
                    corridor,
                    (int(start[0]), int(start[1])),
                    (int(end[0]), int(end[1])),
                    255,
                    thickness,
                )
            distal = self._segment_arm_by_ratio(
                corridor, shoulder, wrist, cutoff, keep_distal=True
            )
            clear = cv2.bitwise_or(clear, cv2.bitwise_and(distal, old_cloth))
        return clear

    def _outerwear_mask(self, parse_map, sleeve, keypoints, shape, garment_attrs=None):
        garment_attrs = dict(garment_attrs or {})
        garment_attrs.setdefault("category", "jacket")
        coat = (parse_map == 7).astype(np.uint8) * 255
        upper = (parse_map == 5).astype(np.uint8) * 255
        torso_seed = cv2.bitwise_or(coat, upper)
        torso_seed = cv2.dilate(torso_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), 1)
        torso_seed = self._extend_hem_to_garment_length(
            torso_seed, parse_map, keypoints, garment_attrs, shape
        )
        # Outerwear defaults to full sleeve when unknown.
        if sleeve in {"", "unknown", "none"}:
            sleeve = "full"
        mask = cv2.bitwise_or(torso_seed, self._sleeve_arm_editable(parse_map, sleeve, keypoints, shape))
        mask = self._retain_connected_garment_components(mask, torso_seed, keypoints, shape)
        return ((mask > 0).astype(np.uint8) * 255)

    def _dress_mask(self, parse_map, sleeve, keypoints, shape):
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        upper = (parse_map == 5).astype(np.uint8) * 255
        dress = (parse_map == 6).astype(np.uint8) * 255
        skirt = (parse_map == 12).astype(np.uint8) * 255
        pants = (parse_map == 9).astype(np.uint8) * 255
        torso_seed = cv2.bitwise_or(upper, cv2.bitwise_or(dress, cv2.bitwise_or(skirt, pants)))
        mask = cv2.bitwise_or(mask, torso_seed)
        cutoff_ratio = self.arm_cutoff_ratios.get(sleeve, 0.5)
        if cutoff_ratio > 0:
            left_arm = (parse_map == 14).astype(np.uint8) * 255
            right_arm = (parse_map == 15).astype(np.uint8) * 255
            if cutoff_ratio < 1.0:
                left_arm = self._cutoff_arm(left_arm, keypoints, "left", cutoff_ratio, shape)
                right_arm = self._cutoff_arm(right_arm, keypoints, "right", cutoff_ratio, shape)
            mask = cv2.bitwise_or(mask, left_arm)
            mask = cv2.bitwise_or(mask, right_arm)
        mask = self._retain_connected_garment_components(mask, torso_seed, keypoints, shape)
        return ((mask > 0).astype(np.uint8) * 255)

    def _jumpsuit_mask(self, parse_map, sleeve, keypoints, shape):
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        upper = (parse_map == 5).astype(np.uint8) * 255
        jumpsuit = (parse_map == 10).astype(np.uint8) * 255
        pants = (parse_map == 9).astype(np.uint8) * 255
        torso_seed = cv2.bitwise_or(upper, cv2.bitwise_or(jumpsuit, pants))
        mask = cv2.bitwise_or(mask, torso_seed)
        cutoff_ratio = self.arm_cutoff_ratios.get(sleeve, 1.0)
        if cutoff_ratio > 0:
            left_arm = (parse_map == 14).astype(np.uint8) * 255
            right_arm = (parse_map == 15).astype(np.uint8) * 255
            if cutoff_ratio < 1.0:
                left_arm = self._cutoff_arm(left_arm, keypoints, "left", cutoff_ratio, shape)
                right_arm = self._cutoff_arm(right_arm, keypoints, "right", cutoff_ratio, shape)
            mask = cv2.bitwise_or(mask, left_arm)
            mask = cv2.bitwise_or(mask, right_arm)
        mask = self._retain_connected_garment_components(mask, torso_seed, keypoints, shape)
        return ((mask > 0).astype(np.uint8) * 255)

    def _lower_body_mask(self, parse_map, shape):
        lower = ((parse_map == 9) | (parse_map == 10) | (parse_map == 12)).astype(np.uint8) * 255
        return lower

    def _adaptive_skin_mask(self, image, face_data):
        h, w = image.shape[:2]
        face_mask = face_data.get("face_mask") if face_data else None
        if face_mask is None or face_mask.shape[:2] != (h, w) or np.count_nonzero(face_mask) < 50:
            return np.zeros((h, w), dtype=np.uint8)

        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        generic_skin = (
            (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 178) &
            (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 135)
        )

        face_pixels = ycrcb[face_mask > 0]
        if len(face_pixels) < 20:
            return (generic_skin.astype(np.uint8) * 255)

        face_cr = face_pixels[:, 1].astype(np.float32)
        face_cb = face_pixels[:, 2].astype(np.float32)
        mean_cr = float(np.mean(face_cr))
        mean_cb = float(np.mean(face_cb))
        std_cr = float(np.std(face_cr))
        std_cb = float(np.std(face_cb))
        cr_tol = max(12.0, std_cr * 2.8)
        cb_tol = max(10.0, std_cb * 2.8)

        adaptive = (
            (np.abs(ycrcb[:, :, 1].astype(np.float32) - mean_cr) <= cr_tol) &
            (np.abs(ycrcb[:, :, 2].astype(np.float32) - mean_cb) <= cb_tol)
        )
        skin_mask = (generic_skin & adaptive).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)

    def _garment_shaped_neck_mask(
        self, image, parse_map, face_data, keypoints, attrs, shape
    ):
        """Editable neck corridor shaped like the TARGET garment neckline.

        high/turtle → tall stand-up collar band under the chin
        round       → shallow crew opening
        v_neck      → deeper triangular chest opening
        collar      → wider lapel-style band
        Never preserves the person's old tee neck.
        """
        h, w = shape
        neck = np.zeros((h, w), dtype=np.uint8)
        if keypoints is None or len(keypoints) < 7:
            return neck

        ls, rs = keypoints[5], keypoints[6]
        if ls[0] <= 0 or rs[0] <= 0:
            return neck

        bbox = face_data.get("bbox", [0, 0, 0, 0]) if face_data else [0, 0, 0, 0]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        chin_y = max(y2, 0)
        if chin_y <= 0:
            chin_y = int(min(ls[1], rs[1]) * 0.72)

        shoulder_y = int(max(ls[1], rs[1]))
        shoulder_span = max(1.0, abs(float(rs[0]) - float(ls[0])))
        center_x = (float(ls[0]) + float(rs[0])) * 0.5
        face_width = float(max(0, x2 - x1))
        neck_type = (attrs or {}).get("neck", "round")

        # Vertical extent & widths depend on garment neck shape.
        if neck_type in {"high", "turtle", "mock"}:
            top_y = max(0, chin_y - max(6, h // 80))
            bottom_y = min(h - 1, shoulder_y + max(10, h // 45))
            top_hw = max(6.0, (face_width * 0.28) if face_width else shoulder_span * 0.14)
            bot_hw = max(top_hw * 1.25, shoulder_span * 0.38)
        elif neck_type == "v_neck":
            top_y = max(0, chin_y - max(2, h // 120))
            bottom_y = min(h - 1, shoulder_y + max(int(shoulder_span * 0.35), h // 20))
            top_hw = max(5.0, (face_width * 0.22) if face_width else shoulder_span * 0.10)
            bot_hw = max(top_hw * 1.1, shoulder_span * 0.22)
        elif neck_type == "collar":
            top_y = max(0, chin_y - max(4, h // 100))
            bottom_y = min(h - 1, shoulder_y + max(14, h // 40))
            top_hw = max(8.0, (face_width * 0.40) if face_width else shoulder_span * 0.20)
            bot_hw = max(top_hw * 1.5, shoulder_span * 0.55)
        else:  # round / scoop / boat / unknown
            top_y = max(0, chin_y - max(2, h // 140))
            bottom_y = min(h - 1, shoulder_y + max(6, h // 55))
            top_hw = max(8.0, (face_width * 0.38) if face_width else shoulder_span * 0.18)
            bot_hw = max(top_hw * 1.35, shoulder_span * 0.48)

        if bottom_y <= top_y:
            bottom_y = top_y + max(12, h // 40)

        if neck_type == "v_neck":
            # Triangle pointing down into the chest.
            poly = np.array([
                [int(max(0, center_x - top_hw)), top_y],
                [int(min(w - 1, center_x + top_hw)), top_y],
                [int(center_x), bottom_y],
            ], dtype=np.int32)
        else:
            poly = np.array([
                [int(max(0, center_x - top_hw)), top_y],
                [int(min(w - 1, center_x + top_hw)), top_y],
                [int(min(w - 1, center_x + bot_hw)), bottom_y],
                [int(max(0, center_x - bot_hw)), bottom_y],
            ], dtype=np.int32)
        cv2.fillPoly(neck, [poly], 255)

        collar_band = np.zeros((h, w), dtype=np.uint8)
        collar_band[top_y:bottom_y, :] = 255
        clothes = ((parse_map == 5) | (parse_map == 6) | (parse_map == 7)).astype(np.uint8) * 255
        neck = cv2.bitwise_or(neck, cv2.bitwise_and(clothes, collar_band))
        dil = 13 if neck_type in {"high", "turtle", "mock", "collar"} else 9
        neck = cv2.dilate(
            neck, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil)), 1
        )
        return ((neck > 0).astype(np.uint8) * 255)

    def _full_neck_editable_mask(self, image, parse_map, face_data, keypoints, shape):
        """Backward-compatible alias — high-collar shaped neck."""
        return self._garment_shaped_neck_mask(
            image, parse_map, face_data, keypoints, {"neck": "high"}, shape
        )

    def _neck_protection_mask(self, image, parse_map, face_data, keypoints, shape):
        """Deprecated alias — neck is never protected."""
        return self._full_neck_editable_mask(
            image, parse_map, face_data, keypoints, shape
        )

    def _refine_editable_mask(self, mask):
        """Remove isolated mask noise without expanding the parsed boundary."""
        binary = ((mask > 0).astype(np.uint8) * 255)
        # Do not use an opening here: it erodes narrow sleeve/collar pixels.
        # Connected-component filtering removes isolated parser noise without
        # changing the surviving garment boundary.
        refined = binary

        h, w = refined.shape
        min_area = max(9, int(round(h * w * 0.00003)))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            refined, connectivity=8
        )
        cleaned = np.zeros_like(refined)
        for label_idx in range(1, num_labels):
            if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_area:
                cleaned[labels == label_idx] = 255
        return cleaned

    def _phone_like_object_mask(self, image, editable_mask, hands_data, keypoints):
        """Find conservative phone candidates supported by a nearby hand."""
        h, w = editable_mask.shape
        support = np.zeros((h, w), dtype=np.uint8)
        for hand_mask in (hands_data or {}).get("masks", {}).values():
            if hand_mask is not None and hand_mask.shape[:2] == (h, w):
                support = cv2.bitwise_or(
                    support, ((hand_mask > 0).astype(np.uint8) * 255)
                )

        wrist_radius = max(6, int(round(min(h, w) * 0.045)))
        if keypoints is not None and len(keypoints) > 10:
            for wrist_idx in (9, 10):
                wrist = keypoints[wrist_idx]
                if wrist[0] > 0 and wrist[1] > 0:
                    cv2.circle(
                        support, (int(wrist[0]), int(wrist[1])), wrist_radius, 255, -1
                    )
        if not np.any(support):
            return np.zeros_like(editable_mask)

        proximity_kernel_size = wrist_radius * 2 + 1
        proximity_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (proximity_kernel_size, proximity_kernel_size)
        )
        near_hand = cv2.dilate(support, proximity_kernel)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        edges = cv2.bitwise_and(edges, editable_mask)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        image_area = float(h * w)
        min_area = image_area * 0.0004
        max_area = image_area * 0.04
        object_mask = np.zeros_like(editable_mask)
        for contour in contours:
            rect = cv2.minAreaRect(contour)
            rect_w, rect_h = rect[1]
            short_side = min(rect_w, rect_h)
            long_side = max(rect_w, rect_h)
            box_area = rect_w * rect_h
            if short_side < 4 or box_area < min_area or box_area > max_area:
                continue
            aspect_ratio = long_side / max(short_side, 1.0)
            rectangularity = cv2.contourArea(contour) / max(box_area, 1.0)
            if not 1.3 <= aspect_ratio <= 3.2 or rectangularity < 0.45:
                continue

            candidate = np.zeros_like(editable_mask)
            box = cv2.boxPoints(rect).astype(np.int32)
            cv2.fillConvexPoly(candidate, box, 255)
            candidate_area = int(np.count_nonzero(candidate))
            if candidate_area == 0:
                continue
            editable_overlap = np.count_nonzero(
                cv2.bitwise_and(candidate, editable_mask)
            ) / candidate_area
            hand_overlap = np.count_nonzero(
                cv2.bitwise_and(candidate, near_hand)
            ) / candidate_area
            if editable_overlap >= 0.65 and hand_overlap >= 0.05:
                object_mask = cv2.bitwise_or(object_mask, candidate)

        return cv2.bitwise_and(object_mask, editable_mask)

    def _arm_keypoints(self, keypoints, side):
        if keypoints is None or len(keypoints) < 11:
            return None, None
        if side == "left":
            shoulder = keypoints[5]
            wrist = keypoints[9]
        else:
            shoulder = keypoints[6]
            wrist = keypoints[10]
        if shoulder[0] <= 0 or wrist[0] <= 0:
            return None, None
        return shoulder.astype(np.float32), wrist.astype(np.float32)

    def _segment_arm_by_ratio(self, arm_mask, shoulder, wrist, ratio, keep_distal=False):
        if shoulder is None or wrist is None:
            return arm_mask.copy()
        ratio = float(np.clip(ratio, 0.0, 1.0))
        ys, xs = np.where(arm_mask > 0)
        if len(xs) == 0:
            return arm_mask.copy()
        arm_vec = wrist - shoulder
        arm_len_sq = float(np.dot(arm_vec, arm_vec))
        if arm_len_sq < 1.0:
            return arm_mask.copy()

        points = np.stack([xs, ys], axis=1).astype(np.float32)
        rel = points - shoulder[None, :]
        t = np.sum(rel * arm_vec[None, :], axis=1) / arm_len_sq
        keep = t > ratio if keep_distal else t <= ratio

        result = np.zeros_like(arm_mask)
        result[ys[keep], xs[keep]] = 255
        return result

    def _torso_seed_from_keypoints(self, keypoints, shape):
        h, w = shape
        seed = np.zeros((h, w), dtype=np.uint8)
        if keypoints is None or len(keypoints) < 13:
            return seed
        required = [5, 6, 11, 12]
        if any(keypoints[idx][0] <= 0 or keypoints[idx][1] <= 0 for idx in required):
            return seed
        pts = np.array([
            keypoints[5],
            keypoints[6],
            keypoints[12],
            keypoints[11],
        ], dtype=np.int32)
        cv2.fillPoly(seed, [pts], 255)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        seed = cv2.dilate(seed, kernel)
        return seed

    def _retain_connected_garment_components(self, mask, torso_seed, keypoints, shape):
        if np.sum(mask > 0) == 0:
            return mask
        seed = torso_seed.copy()
        if np.sum(seed > 0) == 0:
            seed = self._torso_seed_from_keypoints(keypoints, shape)
        if np.sum(seed > 0) == 0:
            return mask

        # Expand seed down the arms so full-sleeve pose corridors stay attached
        # (otherwise short-sleeve gaps disconnect arm tubes from the torso).
        for side in ("left", "right"):
            shoulder, wrist = self._arm_keypoints(keypoints, side)
            if shoulder is None or wrist is None:
                continue
            thick = max(18, int(np.linalg.norm(wrist - shoulder) * 0.28))
            cv2.line(
                seed,
                (int(shoulder[0]), int(shoulder[1])),
                (int(wrist[0]), int(wrist[1])),
                255,
                thick,
            )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        expanded_seed = cv2.dilate(seed, kernel)
        num_labels, labels = cv2.connectedComponents((mask > 0).astype(np.uint8))
        if num_labels <= 1:
            return mask

        keep = np.zeros_like(mask)
        for label_idx in range(1, num_labels):
            component = (labels == label_idx)
            if np.any(component & (expanded_seed > 0)):
                keep[component] = 255
        return keep

    def _cutoff_arm(self, arm_mask, keypoints, side, ratio, shape):
        shoulder, wrist = self._arm_keypoints(keypoints, side)
        return self._segment_arm_by_ratio(arm_mask, shoulder, wrist, ratio, keep_distal=False)

    def _protected_arm_segment(self, arm_mask, keypoints, side, ratio, shape):
        if ratio <= 0:
            return arm_mask.copy()
        if ratio >= 1.0:
            return np.zeros_like(arm_mask)
        shoulder, wrist = self._arm_keypoints(keypoints, side)
        return self._segment_arm_by_ratio(arm_mask, shoulder, wrist, ratio, keep_distal=True)

    def visualize(self, person_image, mask_results, save_path=None):
        h, w = person_image.shape[:2]
        protected = mask_results["protected_mask"]
        editable = mask_results["editable_mask"]
        composite = mask_results["composite_mask"]
        panel1 = person_image.copy()
        panel2 = person_image.copy()
        protected_colored = np.zeros_like(panel2)
        protected_colored[protected > 0] = [0, 255, 0]
        panel2 = cv2.addWeighted(panel2, 0.6, protected_colored, 0.4, 0)
        panel3 = person_image.copy()
        editable_colored = np.zeros_like(panel3)
        editable_colored[editable > 0] = [255, 0, 0]
        panel3 = cv2.addWeighted(panel3, 0.6, editable_colored, 0.4, 0)
        panel4 = person_image.copy()
        panel4 = cv2.addWeighted(panel4, 0.5, composite, 0.5, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(panel1, "ORIGINAL", (10, 30), font, 0.7, (255, 255, 255), 2)
        cv2.putText(panel2, "PROTECTED (Green)", (10, 30), font, 0.7, (0, 255, 0), 2)
        cv2.putText(panel3, "EDITABLE (Red)", (10, 30), font, 0.7, (255, 0, 0), 2)
        cv2.putText(panel4, "COMPOSITE", (10, 30), font, 0.7, (255, 255, 255), 2)
        stats = mask_results["stats"]
        info_text = f"Protected: {stats['protected_pct']}% | Editable: {stats['editable_pct']}%"
        cv2.putText(panel4, info_text, (10, h - 20), font, 0.5, (255, 255, 255), 1)
        top = np.hstack([panel1, panel2])
        bottom = np.hstack([panel3, panel4])
        vis = np.vstack([top, bottom])
        if save_path:
            save_image(vis, save_path)
        return vis

    def save_masks(self, mask_results, output_dir):
        ensure_dir(output_dir)
        save_image(mask_results["protected_mask"], os.path.join(output_dir, "01_protected_mask.png"))
        save_image(mask_results["editable_mask"], os.path.join(output_dir, "02_editable_mask.png"))
        save_image(mask_results["composite_mask"], os.path.join(output_dir, "03_composite_mask.png"))
        if "final_mask" in mask_results:
            save_image(mask_results["final_mask"], os.path.join(output_dir, "04_final_mask.png"))
            np.save(os.path.join(output_dir, "final_mask.npy"), mask_results["final_mask"])
        if "tight_hand_mask" in mask_results:
            save_image(
                mask_results["tight_hand_mask"],
                os.path.join(output_dir, "06_tight_hand_mask.png"),
            )
            np.save(
                os.path.join(output_dir, "tight_hand_mask.npy"),
                mask_results["tight_hand_mask"],
            )
        if "distal_arm_protect" in mask_results:
            save_image(
                mask_results["distal_arm_protect"],
                os.path.join(output_dir, "07_distal_arm_protect.png"),
            )
            np.save(
                os.path.join(output_dir, "distal_arm_protect.npy"),
                mask_results["distal_arm_protect"],
            )
        if np.any(mask_results.get("object_protection_mask", 0)):
            save_image(
                mask_results["object_protection_mask"],
                os.path.join(output_dir, "05_object_protection_mask.png")
            )
            np.save(
                os.path.join(output_dir, "object_protection_mask.npy"),
                mask_results["object_protection_mask"]
            )
        np.save(os.path.join(output_dir, "editable_mask.npy"), mask_results["editable_mask"])
        np.save(os.path.join(output_dir, "protected_mask.npy"), mask_results["protected_mask"])
        log(f"Masks saved to {output_dir}")
