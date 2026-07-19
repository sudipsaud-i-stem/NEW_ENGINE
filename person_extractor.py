"""Stage 1: Person Image Understanding - Extracts Parsing, Pose, Face, Hands, Hair"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import os
import urllib.request

from config import PERSON_MODELS, PERSON_IMAGE_SIZE, SCHP_LABELS, PROTECTED_LABELS, DEVICE, MODELS_DIR, PERSON_CACHE_VERSION
from utils import (log, load_image, save_image, resize_image, normalize_image, free_gpu_memory,
                   print_gpu_status, create_colored_mask, overlay_mask, get_cache_path,
                   load_from_cache, save_to_cache, get_image_hash, draw_keypoints, ensure_dir)


class SCHPPersonParser:
    """Person parsing via IDM-VTON ONNX ATR + LIP fusion.

    Drop-in replacement for the old single SCHP LIP model. Outputs are remapped
    to the existing LIP-20 label IDs so mask_generator / Stage 1 stay unchanged.
    """

    # ATR label → LIP-20 label (SCHP_LABELS). ATR neck(18) → face(13).
    ATR_TO_LIP = np.array(
        [
            0,   # 0 bg
            1,   # 1 hat
            2,   # 2 hair
            4,   # 3 sunglasses
            5,   # 4 upper-clothes
            12,  # 5 skirt
            9,   # 6 pants
            6,   # 7 dress
            0,   # 8 belt → bg
            18,  # 9 left-shoe
            19,  # 10 right-shoe
            13,  # 11 face
            16,  # 12 left-leg
            17,  # 13 right-leg
            14,  # 14 left-arm
            15,  # 15 right-arm
            0,   # 16 bag → bg
            11,  # 17 scarf
            13,  # 18 neck → face (no LIP neck id; shoes own 18/19)
        ],
        dtype=np.uint8,
    )

    def __init__(self, device=DEVICE):
        self.device = device
        self.atr_session = None
        self.lip_session = None
        self.backend = "onnx_atr_lip"
        self.num_classes = 20
        root = os.path.dirname(os.path.abspath(__file__))
        hp = PERSON_MODELS["schp"]
        self.atr_path = hp.get("atr_onnx") or os.path.join(root, "humanparsing", "parsing_atr.onnx")
        self.lip_path = hp.get("lip_onnx") or os.path.join(root, "humanparsing", "parsing_lip.onnx")

    def load(self):
        import onnxruntime as ort

        if not os.path.exists(self.atr_path) or not os.path.exists(self.lip_path):
            raise FileNotFoundError(
                f"ONNX humanparsing weights missing:\n  {self.atr_path}\n  {self.lip_path}"
            )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available and str(self.device).startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        log(f"Loading ONNX ATR+LIP humanparsing ({providers[0]})...")
        self.atr_session = ort.InferenceSession(
            self.atr_path, sess_options=opts, providers=providers
        )
        self.lip_session = ort.InferenceSession(
            self.lip_path, sess_options=opts, providers=providers
        )
        self.backend = "onnx_atr_lip"
        log("ONNX ATR+LIP humanparsing ready")
        return self

    def unload(self):
        self.atr_session = None
        self.lip_session = None
        free_gpu_memory()

    @staticmethod
    def _get_dir(src_point, rot_rad):
        sn, cs = np.sin(rot_rad), np.cos(rot_rad)
        return [
            src_point[0] * cs - src_point[1] * sn,
            src_point[0] * sn + src_point[1] * cs,
        ]

    @staticmethod
    def _get_3rd_point(a, b):
        direct = a - b
        return b + np.array([-direct[1], direct[0]], dtype=np.float32)

    def _get_affine_transform(self, center, scale, rot, output_size, inv=0):
        if not isinstance(scale, np.ndarray):
            scale = np.array([scale, scale], dtype=np.float32)
        src_w = scale[0]
        dst_w = output_size[1]
        dst_h = output_size[0]
        rot_rad = np.pi * rot / 180.0
        src_dir = self._get_dir([0, src_w * -0.5], rot_rad)
        dst_dir = np.array([0, (dst_w - 1) * -0.5], np.float32)
        src = np.zeros((3, 2), dtype=np.float32)
        dst = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = center
        src[1, :] = center + src_dir
        dst[0, :] = [(dst_w - 1) * 0.5, (dst_h - 1) * 0.5]
        dst[1, :] = np.array([(dst_w - 1) * 0.5, (dst_h - 1) * 0.5]) + dst_dir
        src[2:, :] = self._get_3rd_point(src[0, :], src[1, :])
        dst[2:, :] = self._get_3rd_point(dst[0, :], dst[1, :])
        if inv:
            return cv2.getAffineTransform(np.float32(dst), np.float32(src))
        return cv2.getAffineTransform(np.float32(src), np.float32(dst))

    def _transform_logits(self, logits, center, scale, width, height, input_size):
        trans = self._get_affine_transform(center, scale, 0, input_size, inv=1)
        channels = [
            cv2.warpAffine(
                logits[:, :, i],
                trans,
                (int(width), int(height)),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for i in range(logits.shape[2])
        ]
        return np.stack(channels, axis=2)

    def _prep_input(self, image_rgb, input_size):
        img = image_rgb[:, :, ::-1].copy()  # RGB → BGR
        h, w, _ = img.shape
        aspect = input_size[1] * 1.0 / input_size[0]
        center = np.array([w * 0.5, h * 0.5], dtype=np.float32)
        box_w, box_h = float(w - 1), float(h - 1)
        if box_w > aspect * box_h:
            box_h = box_w / aspect
        elif box_w < aspect * box_h:
            box_w = box_h * aspect
        scale = np.array([box_w, box_h], dtype=np.float32)
        trans = self._get_affine_transform(center, scale, 0, np.asarray(input_size))
        warped = cv2.warpAffine(
            img,
            trans,
            (int(input_size[1]), int(input_size[0])),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        tensor = warped.astype(np.float32) / 255.0
        mean = np.array([0.406, 0.456, 0.485], dtype=np.float32)
        std = np.array([0.225, 0.224, 0.229], dtype=np.float32)
        tensor = ((tensor - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
        return tensor, center, scale, w, h

    def _atr_to_lip(self, atr_map):
        atr_map = atr_map.astype(np.int32)
        out = np.zeros_like(atr_map, dtype=np.uint8)
        lut = self.ATR_TO_LIP
        valid = (atr_map >= 0) & (atr_map < len(lut))
        out[valid] = lut[atr_map[valid]]
        return out

    def parse(self, image):
        if self.atr_session is None or self.lip_session is None:
            self.load()

        # ATR @ 512 + hole-fill (IDM-VTON parsing_api)
        image_atr, c, s, w, h = self._prep_input(image, [512, 512])
        atr_out = self.atr_session.run(None, {"input.1": image_atr})
        upsample = torch.nn.Upsample(size=[512, 512], mode="bilinear", align_corners=True)
        atr_logits = (
            upsample(torch.from_numpy(atr_out[1][0]).unsqueeze(0))
            .squeeze()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        atr_logits = self._transform_logits(atr_logits, c, s, w, h, input_size=[512, 512])
        parsing_result = np.argmax(atr_logits, axis=2)
        parsing_result = np.pad(parsing_result, pad_width=1, mode="constant", constant_values=0)

        arm_mask = (parsing_result == 14).astype(np.float32) + (parsing_result == 15).astype(
            np.float32
        )
        upper_cloth_mask = (parsing_result == 4).astype(np.float32) + arm_mask
        img = np.where(upper_cloth_mask, 255, 0).astype(np.uint8)
        img_copy = img.copy()
        flood_mask = np.zeros((img.shape[0] + 2, img.shape[1] + 2), dtype=np.uint8)
        cv2.floodFill(img, flood_mask, (0, 0), 255)
        dst = cv2.bitwise_or(img_copy, cv2.bitwise_not(img))
        parsing_result_filled = dst / 255.0 * 4
        parsing_result_woarm = np.where(
            parsing_result_filled == 4, parsing_result_filled, parsing_result
        )
        filled_hole = (
            cv2.bitwise_and(
                np.where(parsing_result_filled == 4, 255, 0),
                np.where(parsing_result != 4, 255, 0),
            )
            - (arm_mask * 255).astype(np.uint8)
        )
        contours, _ = cv2.findContours(
            filled_hole.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1
        )
        refine_hole_mask = np.zeros_like(parsing_result, dtype=np.uint8)
        for i in range(len(contours)):
            if abs(cv2.contourArea(contours[i], True)) > 2000:
                cv2.drawContours(refine_hole_mask, contours, i, color=255, thickness=-1)
        refine_hole_mask = refine_hole_mask + (arm_mask * 255).astype(np.uint8)
        parsing_result = np.where(refine_hole_mask, parsing_result, parsing_result_woarm)
        parsing_result = parsing_result[1:-1, 1:-1]

        # LIP @ 473 for neck fusion
        image_lip, c, s, w, h = self._prep_input(image, [473, 473])
        lip_out = self.lip_session.run(None, {"input.1": image_lip})
        upsample = torch.nn.Upsample(size=[473, 473], mode="bilinear", align_corners=True)
        lip_logits = (
            upsample(torch.from_numpy(lip_out[1][0]).unsqueeze(0))
            .squeeze()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        lip_logits = self._transform_logits(lip_logits, c, s, w, h, input_size=[473, 473])
        parsing_result_lip = np.argmax(lip_logits, axis=2)
        neck_mask = np.logical_and(
            np.logical_not((parsing_result_lip == 13).astype(np.float32)),
            (parsing_result == 11).astype(np.float32),
        )
        parsing_result = np.where(neck_mask, 18, parsing_result)

        # Remap ATR(+neck) → LIP-20 for the rest of NEW_ENGINE
        return self._atr_to_lip(parsing_result)

    def get_region_mask(self, parse_map, labels):
        mask = np.zeros_like(parse_map, dtype=np.uint8)
        for label_name in labels:
            for idx, name in SCHP_LABELS.items():
                if name == label_name:
                    mask[parse_map == idx] = 255
        return mask

    def visualize(self, image, parse_map, save_path=None):
        colored = create_colored_mask(parse_map, num_classes=self.num_classes)
        overlay = overlay_mask(image, parse_map, alpha=0.5)
        vis = np.hstack([image, colored, overlay])
        if save_path:
            save_image(vis, save_path)
        return vis


class DWPoseEstimator:
    """DWPose for 2D human pose estimation using ONNX runtime."""
    def __init__(self, device=DEVICE):
        self.device = device
        self.model_path = PERSON_MODELS["dwpose"]["path"]
        self.session = None
        self.input_size = (288, 384)  # (W, H) for cv2.resize; model expects H=384, W=288
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        self.body_connections = [
            (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)
        ]

    def _download_model(self):
        if os.path.exists(self.model_path):
            return
        log("Downloading DWPose model...")
        ensure_dir(os.path.dirname(self.model_path))
        url = PERSON_MODELS["dwpose"]["url"]
        try:
            urllib.request.urlretrieve(url, self.model_path)
            log("DWPose model downloaded")
        except Exception as e:
            log(f"Error downloading DWPose: {e}")

    def load(self):
        self._download_model()
        try:
            import onnxruntime as ort
            available = ort.get_available_providers()
            providers = []
            if 'CUDAExecutionProvider' in available:
                providers.append('CUDAExecutionProvider')
            providers.append('CPUExecutionProvider')
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            log("DWPose ONNX model loaded")
        except Exception as e:
            log(f"ONNX Runtime not available: {e}")
            log("Will use fallback pose estimation")
        return self

    def unload(self):
        self.session = None
        free_gpu_memory()

    def _fallback_pose(self, image):
        h, w = image.shape[:2]
        keypoints = np.array([
            [w * 0.5, h * 0.15], [w * 0.45, h * 0.13], [w * 0.55, h * 0.13],
            [w * 0.4, h * 0.12], [w * 0.6, h * 0.12],
            [w * 0.35, h * 0.3], [w * 0.65, h * 0.3],
            [w * 0.25, h * 0.45], [w * 0.75, h * 0.45],
            [w * 0.2, h * 0.6], [w * 0.8, h * 0.6],
            [w * 0.4, h * 0.55], [w * 0.6, h * 0.55],
            [w * 0.35, h * 0.75], [w * 0.65, h * 0.75],
            [w * 0.35, h * 0.95], [w * 0.65, h * 0.95],
        ])
        return keypoints

    def _get_model_input_size(self):
        try:
            if self.session is None:
                return self.input_size
            input_meta = self.session.get_inputs()[0]
            shape = input_meta.shape
            if len(shape) >= 4:
                height = shape[2]
                width = shape[3]
                if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
                    return (width, height)
        except Exception:
            pass
        return self.input_size

    def estimate(self, image):
        if self.session is None:
            self.load()
        if self.session is None:
            log("Using fallback pose estimation")
            return self._fallback_pose(image)
        h, w = image.shape[:2]
        model_input_size = self._get_model_input_size()
        img_resized = resize_image(image, model_input_size)
        img_tensor = normalize_image(img_resized)
        img_tensor = np.transpose(img_tensor, (2, 0, 1))
        img_tensor = np.expand_dims(img_tensor, axis=0).astype(np.float32)
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: img_tensor})
        # SimCC format: simcc_x (1, 133, W_bins), simcc_y (1, 133, H_bins)
        simcc_x = outputs[0][0]  # (133, 576)
        simcc_y = outputs[1][0]  # (133, 768)
        x_bins = simcc_x.shape[1]
        y_bins = simcc_y.shape[1]
        # Use only first 17 body keypoints (COCO order)
        keypoints = []
        for i in range(17):
            x = int(np.argmax(simcc_x[i]) * w / x_bins)
            y = int(np.argmax(simcc_y[i]) * h / y_bins)
            keypoints.append([x, y])
        return np.array(keypoints)

    def get_arm_regions(self, keypoints, image_shape):
        h, w = image_shape[:2]
        left_arm = np.zeros((h, w), dtype=np.uint8)
        if all(keypoints[i][0] > 0 for i in [5, 7, 9]):
            pts = np.array([keypoints[5], keypoints[7], keypoints[9]], np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(left_arm, [pts], 255)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (40, 40))
            left_arm = cv2.dilate(left_arm, kernel)
        right_arm = np.zeros((h, w), dtype=np.uint8)
        if all(keypoints[i][0] > 0 for i in [6, 8, 10]):
            pts = np.array([keypoints[6], keypoints[8], keypoints[10]], np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(right_arm, [pts], 255)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (40, 40))
            right_arm = cv2.dilate(right_arm, kernel)
        return {"left_arm": left_arm, "right_arm": right_arm}

    def visualize(self, image, keypoints, save_path=None):
        vis = draw_keypoints(image, keypoints, self.body_connections)
        if save_path:
            save_image(vis, save_path)
        return vis


class FaceExtractor:
    """Face detection and landmark extraction using InsightFace."""
    def __init__(self, device=DEVICE):
        self.device = device
        self.model = None
        self.model_name = PERSON_MODELS["insightface"]["model_name"]
        self.model_path = PERSON_MODELS["insightface"]["path"]

    def load(self):
        model_dir = os.path.join(self.model_path, "models", self.model_name)
        if not os.path.exists(model_dir):
            log("InsightFace model files not present; using fallback face detection.")
            self.model = None
            return self
        try:
            import insightface
            from insightface.app import FaceAnalysis
            log("Loading InsightFace...")
            self.model = FaceAnalysis(name=self.model_name, root=self.model_path)
            self.model.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(320, 320))
            log("InsightFace loaded")
        except Exception as e:
            log(f"InsightFace not available: {e}")
            log("Using fallback face detection.")
            self.model = None
        return self

    def unload(self):
        self.model = None
        free_gpu_memory()

    def _fallback_face(self, image):
        h, w = image.shape[:2]
        face_box = [int(w * 0.3), int(h * 0.05), int(w * 0.7), int(h * 0.35)]
        landmarks = np.array([
            [w * 0.4, h * 0.15], [w * 0.6, h * 0.15],
            [w * 0.5, h * 0.22], [w * 0.45, h * 0.28], [w * 0.55, h * 0.28]
        ])
        return {
            "bbox": face_box,
            "landmarks": landmarks,
            "face_mask": self._create_face_mask(image.shape[:2], face_box)
        }

    def _create_face_mask(self, shape, bbox):
        mask = np.zeros(shape, dtype=np.uint8)
        x1, y1, x2, y2 = bbox
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        axes = ((x2 - x1) // 2, (y2 - y1) // 2)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        return mask

    def extract(self, image):
        if self.model is None:
            self.load()
        if self.model is None:
            return self._fallback_face(image)
        faces = self.model.get(image)
        if len(faces) == 0:
            log("No face detected, using fallback")
            return self._fallback_face(image)
        face = faces[0]
        bbox = face.bbox.astype(int).tolist()
        landmarks = face.landmark_2d_106 if hasattr(face, 'landmark_2d_106') else face.kps
        return {
            "bbox": bbox,
            "landmarks": landmarks,
            "face_mask": self._create_face_mask(image.shape[:2], bbox),
            "det_score": float(face.det_score) if hasattr(face, 'det_score') else 0.9
        }

    def visualize(self, image, face_data, save_path=None):
        vis = image.copy()
        bbox = face_data["bbox"]
        landmarks = face_data["landmarks"]
        cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        for pt in landmarks:
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(vis, (x, y), 3, (255, 0, 0), -1)
        mask = face_data["face_mask"]
        mask_colored = np.zeros_like(vis)
        mask_colored[mask > 0] = [255, 0, 255]
        vis = cv2.addWeighted(vis, 0.7, mask_colored, 0.3, 0)
        if save_path:
            save_image(vis, save_path)
        return vis


class HairExtractor:
    """Hair segmentation using SCHP parsing + refinement."""
    def __init__(self, device=DEVICE):
        self.device = device

    def extract(self, image, parse_map):
        hair_mask = (parse_map == 2).astype(np.uint8) * 255
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 80])
        dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)
        combined = cv2.bitwise_and(hair_mask, dark_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        hair_mask = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_OPEN, kernel)
        return hair_mask

    def visualize(self, image, hair_mask, save_path=None):
        mask_colored = np.zeros_like(image)
        mask_colored[hair_mask > 0] = [255, 165, 0]
        vis = cv2.addWeighted(image, 0.6, mask_colored, 0.4, 0)
        if save_path:
            save_image(vis, save_path)
        return vis


class HandExtractor:
    """Atomic hand masks: tight MediaPipe convex hull per hand (no SCHP pad)."""

    def __init__(self, device=DEVICE):
        self.device = device
        self.mp_hands = None
        self.hands = None

    def load(self):
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.35,
                min_tracking_confidence=0.35,
            )
            log("MediaPipe Hands loaded (atomic hull mode)")
        except Exception as e:
            log(f"MediaPipe not available: {e}")
            log("Using wrist/parse fallback for hands.")
        return self

    def unload(self):
        if self.hands:
            self.hands.close()
        self.hands = None
        self.mp_hands = None
        free_gpu_memory()

    @staticmethod
    def _normalize_hand_label(label):
        raw = (label or "").lower().replace(" ", "_")
        if raw in {"left", "left_hand"}:
            return "left_hand"
        if raw in {"right", "right_hand"}:
            return "right_hand"
        return raw or "hand"

    # MediaPipe Hands topology (21 landmarks).
    _HAND_CONNECTIONS = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17), (5, 17),
    )
    _PALM_IDX = (0, 1, 2, 5, 9, 13, 17)

    @classmethod
    def _tight_hull_from_landmarks(cls, landmarks, shape):
        """Atomic hand silhouette that follows fingers (not a webbing-filled convex hull).

        Full convex hull traps shirt pixels between spread fingers over the torso,
        which becomes blue ghosting after try-on. We fill the palm hull and thick
        finger bones so the hand stays one unit without sealing garment webbing.
        """
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3:
            return mask
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        ipt = pts.astype(np.int32)

        # Palm as one filled unit.
        palm = ipt[list(cls._PALM_IDX)]
        if len(palm) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(palm), 255)

        # Finger thickness from hand scale (wrist→middle MCP).
        scale = float(np.linalg.norm(pts[9] - pts[0])) if len(pts) > 9 else 40.0
        bone_t = max(6, int(round(scale * 0.22)))
        tip_r = max(5, int(round(scale * 0.14)))
        for a, b in cls._HAND_CONNECTIONS:
            if a < len(ipt) and b < len(ipt):
                cv2.line(mask, tuple(ipt[a]), tuple(ipt[b]), 255, bone_t, cv2.LINE_AA)
        for i in (4, 8, 12, 16, 20):
            if i < len(ipt):
                cv2.circle(mask, tuple(ipt[i]), tip_r, 255, -1, cv2.LINE_AA)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1
        )
        return mask

    def _fallback_wrist_hand(self, parse_map, keypoints, side, parse_label):
        """Tiny wrist disk ∩ distal parse arm — only if MediaPipe misses a hand."""
        h, w = parse_map.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if keypoints is None or len(keypoints) < 11:
            return mask
        shoulder = keypoints[5 if side == "left" else 6].astype(np.float32)
        wrist = keypoints[9 if side == "left" else 10].astype(np.float32)
        if shoulder[0] <= 0 or wrist[0] <= 0:
            return mask
        arm = (parse_map == parse_label).astype(np.uint8) * 255
        arm_len = float(np.linalg.norm(wrist - shoulder))
        r = max(10, int(arm_len * 0.10))
        disk = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(disk, (int(wrist[0]), int(wrist[1])), r, 255, -1)
        if arm_len > 1.0:
            unit = (wrist - shoulder) / arm_len
            tip = (wrist + unit * max(10.0, arm_len * 0.08)).astype(np.int32)
            cv2.circle(disk, (int(tip[0]), int(tip[1])), r, 255, -1)
        if np.count_nonzero(arm) > 0:
            mask = cv2.bitwise_and(disk, arm)
        else:
            mask = disk
        clothes = ((parse_map == 5) | (parse_map == 6) | (parse_map == 7)).astype(np.uint8) * 255
        return cv2.bitwise_and(mask, cv2.bitwise_not(clothes))

    def extract(self, image, keypoints=None, parse_map=None):
        """Atomic hands: MediaPipe hull only. Parse/wrist is fallback if MP misses."""
        if self.hands is None:
            self.load()

        h, w = image.shape[:2]
        hands_data = {"left_hand": None, "right_hand": None, "masks": {}}

        if self.hands is not None:
            results = self.hands.process(image)
            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    hand_label = self._normalize_hand_label(
                        handedness.classification[0].label
                    )
                    landmarks = np.array(
                        [[lm.x * w, lm.y * h] for lm in hand_landmarks.landmark]
                    )
                    hands_data[hand_label] = landmarks
                    # Atomic unit: hull alone — do NOT OR with SCHP arm/forearm.
                    hull = self._tight_hull_from_landmarks(landmarks, (h, w))
                    prev = hands_data["masks"].get(hand_label)
                    if prev is None or np.count_nonzero(hull) > np.count_nonzero(prev):
                        hands_data["masks"][hand_label] = hull

        # Fallback only for missing sides (pocket / occlusion).
        if parse_map is not None and keypoints is not None:
            for side, lbl in (("left", 14), ("right", 15)):
                key = f"{side}_hand"
                if key in hands_data["masks"] and np.count_nonzero(hands_data["masks"][key]) > 30:
                    continue
                fb = self._fallback_wrist_hand(parse_map, keypoints, side, lbl)
                if np.count_nonzero(fb) > 15:
                    hands_data["masks"][key] = fb

        return hands_data

    def visualize(self, image, hands_data, save_path=None):
        vis = image.copy()
        colors = {"left_hand": (0, 255, 255), "right_hand": (255, 0, 255)}
        for hand_label, landmarks in [("left_hand", hands_data.get("left_hand")), ("right_hand", hands_data.get("right_hand"))]:
            if landmarks is not None:
                color = colors.get(hand_label, (0, 255, 0))
                for pt in landmarks:
                    x, y = int(pt[0]), int(pt[1])
                    cv2.circle(vis, (x, y), 4, color, -1)
        for hand_label, mask in hands_data.get("masks", {}).items():
            if mask is not None:
                color = colors.get(hand_label, (0, 255, 0))
                overlay = np.zeros_like(vis)
                overlay[mask > 0] = color
                vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)
        if save_path:
            save_image(vis, save_path)
        return vis


class PersonExtractor:
    """Main class for Stage 1: Person Image Understanding."""
    def __init__(self, device=DEVICE):
        self.device = device
        self.parser = SCHPPersonParser(device)
        self.pose_estimator = DWPoseEstimator(device)
        self.face_extractor = FaceExtractor(device)
        self.hair_extractor = HairExtractor(device)
        self.hand_extractor = HandExtractor(device)
        self.loaded_modules = []

    def load_all(self):
        log("=" * 60)
        log("Loading Person Extractor Models...")
        log("=" * 60)
        self.parser.load()
        self.pose_estimator.load()
        self.face_extractor.load()
        self.hand_extractor.load()
        self.loaded_modules = ['parser', 'pose', 'face', 'hands']
        log("All person extractor models loaded!")
        print_gpu_status()
        return self

    def unload_all(self):
        log("Unloading person extractor models...")
        self.parser.unload()
        self.pose_estimator.unload()
        self.face_extractor.unload()
        self.hand_extractor.unload()
        self.loaded_modules = []
        log("All models unloaded")
        print_gpu_status()

    def extract(self, image_path, use_cache=True):
        log("\n" + "="*60)
        log("STAGE 1: Person Extraction")
        log("="*60)
        log(f"Image: {image_path}")
        image = load_image(image_path, size=PERSON_IMAGE_SIZE)
        img_hash = get_image_hash(image)
        cache_key = f"person_{PERSON_CACHE_VERSION}_{img_hash}"
        if use_cache:
            cached = load_from_cache(cache_key)
            if cached is not None:
                log("Using cached person extraction")
                # Rebuild full results from cache
                face_bbox = cached["face_bbox"].tolist()
                face_mask = cached["face_mask"]
                left_mask = cached["hand_masks_left"]
                right_mask = cached["hand_masks_right"]
                hands_data = {"left_hand": None, "right_hand": None, "masks": {}}
                if np.any(left_mask): hands_data["masks"]["left_hand"] = left_mask
                if np.any(right_mask): hands_data["masks"]["right_hand"] = right_mask
                return {
                    "image": image, "image_path": image_path, "image_size": image.shape[:2],
                    "parse_map": cached["parse_map"], "parse_labels": SCHP_LABELS,
                    "keypoints": cached["keypoints"], "keypoint_names": self.pose_estimator.keypoint_names,
                    "face": {"bbox": face_bbox, "landmarks": np.zeros((5,2)), "face_mask": face_mask},
                    "hair_mask": cached["hair_mask"], "hands": hands_data,
                    "parser_backend": cached.get("parser_backend", "unknown").item() if hasattr(cached.get("parser_backend", "unknown"), "item") else cached.get("parser_backend", "unknown"),
                }
        self.load_all()
        results = {"image": image, "image_path": image_path, "image_size": image.shape[:2]}
        log("\n[1/5] Running SCHP Person Parsing...")
        parse_map = self.parser.parse(image)
        results["parse_map"] = parse_map
        results["parse_labels"] = SCHP_LABELS
        results["parser_backend"] = self.parser.backend
        log(f"  Parsing complete. Backend: {self.parser.backend} | Found {len(np.unique(parse_map))} classes")
        log("\n[2/5] Running DWPose Estimation...")
        keypoints = self.pose_estimator.estimate(image)
        results["keypoints"] = keypoints
        results["keypoint_names"] = self.pose_estimator.keypoint_names
        log(f"  Pose estimation complete. {len(keypoints)} keypoints detected")
        log("\n[3/5] Running Face Extraction...")
        face_data = self.face_extractor.extract(image)
        results["face"] = face_data
        log(f"  Face extraction complete. Detection score: {face_data.get('det_score', 'N/A')}")
        log("\n[4/5] Running Hair Extraction...")
        hair_mask = self.hair_extractor.extract(image, parse_map)
        results["hair_mask"] = hair_mask
        log("  Hair extraction complete")
        log("\n[5/5] Running Hand Extraction...")
        hands_data = self.hand_extractor.extract(image, keypoints, parse_map=parse_map)
        results["hands"] = hands_data
        log(f"  Hand extraction complete. Found {len(hands_data.get('masks', {}))} hands")
        if use_cache:
            cache_data = {
                "parse_map": parse_map,
                "keypoints": keypoints,
                "face_bbox": np.array(face_data["bbox"]),
                "hair_mask": hair_mask,
                "face_mask": face_data["face_mask"],
                "hand_masks_left": hands_data["masks"].get("left_hand", np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)),
                "hand_masks_right": hands_data["masks"].get("right_hand", np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)),
                "parser_backend": np.array(self.parser.backend),
            }
            save_to_cache(cache_key, cache_data)
        log("\n" + "="*60)
        log("Person Extraction Complete!")
        log("="*60)
        print_gpu_status()
        return results

    def visualize_all(self, results, output_dir):
        ensure_dir(output_dir)
        image = results["image"]
        self.parser.visualize(image, results["parse_map"], save_path=os.path.join(output_dir, "01_parsing.png"))
        self.pose_estimator.visualize(image, results["keypoints"], save_path=os.path.join(output_dir, "02_pose.png"))
        self.face_extractor.visualize(image, results["face"], save_path=os.path.join(output_dir, "03_face.png"))
        self.hair_extractor.visualize(image, results["hair_mask"], save_path=os.path.join(output_dir, "04_hair.png"))
        self.hand_extractor.visualize(image, results["hands"], save_path=os.path.join(output_dir, "05_hands.png"))
        self._create_combined_visualization(results, output_dir)
        log(f"All visualizations saved to {output_dir}")

    def _create_combined_visualization(self, results, output_dir):
        image = results["image"]
        h, w = image.shape[:2]
        protected = np.zeros_like(image)
        face_mask = results["face"]["face_mask"]
        protected[face_mask > 0] = [0, 255, 0]
        hair_mask = results["hair_mask"]
        protected[hair_mask > 0] = [255, 165, 0]
        for hand_label, mask in results["hands"].get("masks", {}).items():
            if mask is not None:
                protected[mask > 0] = [0, 255, 255]
        parse_map = results["parse_map"]
        left_arm = (parse_map == 14).astype(np.uint8) * 255
        right_arm = (parse_map == 15).astype(np.uint8) * 255
        protected[left_arm > 0] = [255, 0, 255]
        protected[right_arm > 0] = [255, 0, 255]
        combined = cv2.addWeighted(image, 0.5, protected, 0.5, 0)
        legend_y = 30
        legend_items = [
            ([0, 255, 0], "Face (PROTECTED)"),
            ([255, 165, 0], "Hair (PROTECTED)"),
            ([0, 255, 255], "Hands (PROTECTED)"),
            ([255, 0, 255], "Arms (PROTECTED)"),
        ]
        for color, label in legend_items:
            cv2.rectangle(combined, (10, legend_y - 15), (30, legend_y + 5), color, -1)
            cv2.putText(combined, label, (35, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            legend_y += 25
        save_image(combined, os.path.join(output_dir, "06_combined_protected.png"))
