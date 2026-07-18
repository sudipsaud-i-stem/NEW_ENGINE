"""Stage 3: Smart Dynamic Mask Generator"""
import cv2
import numpy as np
import os

from config import PROTECTED_LABELS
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
        self.arm_cutoff_ratios = {
            'sleeveless': 0.0, 'short': 0.18, 'half': 0.32,
            'three_quarter': 0.55, 'full': 1.0, 'long': 1.0, 'unknown': 0.0
        }
        self.lower_categories = {"pants", "trousers", "jeans", "shorts", "skirt", "lower_body", "bottom"}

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
        garment_attrs = garment_results["attributes"]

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
        garment_region_mask = cv2.bitwise_and(garment_region_mask, body_mask)
        log(f"  Garment region: {np.sum(garment_region_mask > 0) / (h*w) * 100:.1f}%")
        log("\n[3/4] Building EDITABLE mask...")
        editable_mask = cv2.bitwise_and(garment_region_mask, cv2.bitwise_not(protected_mask))
        log("\n[4/4] Refining mask edges...")
        if self.exact_edges:
            # Keep hard boundaries from parser labels (no expansion)
            editable_mask = ((editable_mask > 0).astype(np.uint8) * 255)
            protected_mask = ((protected_mask > 0).astype(np.uint8) * 255)
        else:
            editable_mask = morphological_smooth(editable_mask, blur_radius=self.blur_radius)
            protected_mask = morphological_smooth(protected_mask, blur_radius=7)
        editable_mask = cv2.bitwise_and(editable_mask, garment_region_mask)
        editable_mask = cv2.bitwise_and(editable_mask, cv2.bitwise_not(protected_mask))
        # Safety fallback: if editable is still empty, use keypoint-based torso region
        if np.sum(editable_mask > 0) < 1000:
            log("WARNING: Editable mask too small, applying parse-label fallback")
            # Fallback remains exact by using parser labels only
            fallback_labels = [5, 6, 7, 9, 10, 12]  # upper, dress, coat, pants, jumpsuit, skirt
            fallback = np.zeros((h, w), dtype=np.uint8)
            for lbl in fallback_labels:
                fallback = cv2.bitwise_or(fallback, ((parse_map == lbl).astype(np.uint8) * 255))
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

        # The inpaint mask must contain editable pixels only. Including protected
        # pixels here would explicitly ask the downstream model to redraw them.
        final_mask = self._refine_editable_mask(editable_mask)
        final_mask = cv2.bitwise_and(final_mask, garment_region_mask)
        final_mask = cv2.bitwise_and(final_mask, body_mask)
        final_mask = cv2.bitwise_and(final_mask, cv2.bitwise_not(protected_mask))
        final_mask = cv2.bitwise_and(final_mask, cv2.bitwise_not(object_protection_mask))
        editable_mask = final_mask.copy()

        composite_mask = np.zeros((h, w, 3), dtype=np.uint8)
        composite_mask[protected_mask > 0] = [0, 255, 0]
        composite_mask[editable_mask > 0] = [255, 0, 0]
        composite_mask[object_protection_mask > 0] = [0, 255, 255]

        results = {
            "protected_mask": protected_mask, "editable_mask": editable_mask,
            "garment_region_mask": garment_region_mask, "composite_mask": composite_mask,
            "object_protection_mask": object_protection_mask,
            "final_mask": final_mask, "image_shape": (h, w), "garment_attrs": garment_attrs,
            "protected_labels": PROTECTED_LABELS,
            "stats": {
                "protected_pct": round(np.sum(protected_mask > 0) / (h*w) * 100, 2),
                "editable_pct": round(np.sum(editable_mask > 0) / (h*w) * 100, 2),
                "garment_region_pct": round(np.sum(garment_region_mask > 0) / (h*w) * 100, 2),
                "object_protection_pct": round(np.sum(object_protection_mask > 0) / (h*w) * 100, 2),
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
        face_mask = face_data.get("face_mask")
        if face_mask is not None:
            protected = cv2.bitwise_or(protected, face_mask)
        if hair_mask is not None:
            protected = cv2.bitwise_or(protected, hair_mask)
        for hand_label, hand_mask in hands_data.get("masks", {}).items():
            if hand_mask is not None:
                protected = cv2.bitwise_or(protected, hand_mask)
        sleeve = garment_attrs.get("sleeve", "unknown") if garment_attrs else "unknown"
        cutoff_ratio = self.arm_cutoff_ratios.get(sleeve, self.arm_cutoff_ratios['unknown'])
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
        neck_mask = self._neck_protection_mask(image, parse_map, face_data, keypoints, shape)
        protected = cv2.bitwise_or(protected, neck_mask)
        for label_idx in [1, 4]:
            region = (parse_map == label_idx).astype(np.uint8) * 255
            protected = cv2.bitwise_or(protected, region)
        for label_idx in [16, 17, 18, 19]:
            region = (parse_map == label_idx).astype(np.uint8) * 255
            protected = cv2.bitwise_or(protected, region)
        # Exact mode: no broad dilation here (avoids circular over-protection)
        return ((protected > 0).astype(np.uint8) * 255)

    def _build_garment_region_mask(self, parse_map, garment_attrs, keypoints, shape):
        h, w = shape
        category = (garment_attrs.get("category", "unknown") or "unknown").lower().strip()
        sleeve = garment_attrs.get("sleeve", "unknown")
        garment_region = np.zeros((h, w), dtype=np.uint8)

        if category in ["shirt", "tshirt", "top", "blouse", "sweater", "hoodie"]:
            garment_region = self._upper_body_mask(parse_map, sleeve, keypoints, shape)
        elif category in ["jacket", "coat"]:
            garment_region = self._outerwear_mask(parse_map, sleeve, keypoints, shape)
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
                garment_region = self._upper_body_mask(parse_map, sleeve, keypoints, shape)
        return garment_region

    def _upper_body_mask(self, parse_map, sleeve, keypoints, shape):
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        upper_clothes = (parse_map == 5).astype(np.uint8) * 255
        dress_region = (parse_map == 6).astype(np.uint8) * 255
        coat_region = (parse_map == 7).astype(np.uint8) * 255
        torso_seed = cv2.bitwise_or(upper_clothes, cv2.bitwise_or(dress_region, coat_region))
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

    def _outerwear_mask(self, parse_map, sleeve, keypoints, shape):
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        coat = (parse_map == 7).astype(np.uint8) * 255
        upper = (parse_map == 5).astype(np.uint8) * 255
        torso_seed = cv2.bitwise_or(coat, upper)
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

    def _neck_protection_mask(self, image, parse_map, face_data, keypoints, shape):
        h, w = shape
        neck = np.zeros((h, w), dtype=np.uint8)

        if keypoints is None or len(keypoints) < 7:
            return neck

        ls = keypoints[5]
        rs = keypoints[6]
        if ls[0] <= 0 or rs[0] <= 0:
            return neck

        bbox = face_data.get("bbox", [0, 0, 0, 0]) if face_data else [0, 0, 0, 0]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        face_bottom = max(y2, 0)
        if face_bottom <= 0:
            face_bottom = int(min(ls[1], rs[1]) * 0.72)

        shoulder_y = int(max(ls[1], rs[1]))
        if shoulder_y <= face_bottom:
            shoulder_y = face_bottom + max(6, h // 80)

        shoulder_span = max(1.0, abs(float(rs[0]) - float(ls[0])))
        face_width = float(max(0, x2 - x1))
        center_x = (float(ls[0]) + float(rs[0])) * 0.5
        if face_width > 0:
            center_x = (center_x + (x1 + x2) * 0.5) * 0.5
            top_half_width = max(4.0, face_width * 0.28)
        else:
            top_half_width = max(4.0, shoulder_span * 0.12)
        bottom_half_width = max(top_half_width * 1.15, shoulder_span * 0.20)

        poly = np.array([
            [int(max(0, center_x - top_half_width)), face_bottom],
            [int(min(w - 1, center_x + top_half_width)), face_bottom],
            [int(min(w - 1, center_x + bottom_half_width)), shoulder_y],
            [int(max(0, center_x - bottom_half_width)), shoulder_y],
        ], dtype=np.int32)
        cv2.fillPoly(neck, [poly], 255)

        skin_mask = self._adaptive_skin_mask(image, face_data)
        face_mask = face_data.get("face_mask") if face_data else None
        chin_support = np.zeros((h, w), dtype=np.uint8)
        if face_mask is not None and face_mask.shape[:2] == (h, w):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            chin_support = cv2.dilate(face_mask, kernel, iterations=1)
            chin_support = cv2.bitwise_and(chin_support, neck)

        # SCHP-LIP has no dedicated neck label, and often assigns the exposed
        # neck to upper-clothes.  Preserve the pose/face-defined neck corridor
        # whenever semantic or calibrated skin evidence is unavailable.
        parser_skin = ((parse_map == 13) | (parse_map == 14) | (parse_map == 15)).astype(np.uint8) * 255
        evidence = cv2.bitwise_or(skin_mask, cv2.bitwise_or(parser_skin, chin_support))
        if np.count_nonzero(cv2.bitwise_and(neck, evidence)) < max(12, int(np.count_nonzero(neck) * 0.08)):
            evidence = neck
        neck = cv2.bitwise_and(neck, evidence)
        return ((neck > 0).astype(np.uint8) * 255)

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

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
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
