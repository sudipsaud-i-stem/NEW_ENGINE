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
    """Self-Correction Human Parsing (SCHP) for person segmentation."""
    def __init__(self, device=DEVICE):
        self.device = device
        self.model = None
        self.processor = None
        self.backend = "custom"
        self.model_path = PERSON_MODELS["schp"]["path"]
        self.hf_model_name = PERSON_MODELS["schp"].get("hf_model_name")
        self.num_classes = 20
        self.input_size = (473, 473)

    def _download_model(self):
        if os.path.exists(self.model_path):
            log("SCHP model already exists")
            return
        log("Downloading SCHP model...")
        ensure_dir(os.path.dirname(self.model_path))
        url = PERSON_MODELS["schp"]["url"]
        try:
            urllib.request.urlretrieve(url, self.model_path)
            log(f"SCHP model downloaded to {self.model_path}")
        except Exception as e:
            log(f"Error downloading SCHP: {e}")
            log("Please download manually from: https://github.com/GoGoDuck912/Self-Correction-Human-Parsing")

    def _build_model(self):
        log("Building SCHP ResNet-101 model...")

        class Bottleneck(nn.Module):
            expansion = 4
            def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
                super().__init__()
                self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
                self.bn1 = nn.BatchNorm2d(planes)
                self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
                self.bn2 = nn.BatchNorm2d(planes)
                self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
                self.bn3 = nn.BatchNorm2d(planes * 4)
                self.relu = nn.ReLU(inplace=True)
                self.downsample = downsample
            def forward(self, x):
                residual = self.downsample(x) if self.downsample else x
                out = self.relu(self.bn1(self.conv1(x)))
                out = self.relu(self.bn2(self.conv2(out)))
                out = self.bn3(self.conv3(out))
                return self.relu(out + residual)

        class SCHPNet(nn.Module):
            def __init__(self, num_classes=20):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(64)
                self.relu1 = nn.ReLU(inplace=False)
                self.conv2 = nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(64)
                self.relu2 = nn.ReLU(inplace=False)
                self.conv3 = nn.Conv2d(64, 128, 3, stride=1, padding=1, bias=False)
                self.bn3 = nn.BatchNorm2d(128)
                self.relu3 = nn.ReLU(inplace=False)
                self.relu = nn.ReLU(inplace=True)
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
                self.inplanes = 128
                self.layer1 = self._make_layer(Bottleneck, 64, 3)
                self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2)
                self.layer3 = self._make_layer(Bottleneck, 256, 23, stride=2)
                self.layer4 = self._make_layer(Bottleneck, 512, 3, stride=1, dilation=2)
                self.context_encoding = nn.ModuleDict({
                    'stages': nn.ModuleList([
                        nn.Sequential(nn.AdaptiveAvgPool2d(s), nn.Conv2d(2048, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
                        for s in [1, 2, 3, 6]
                    ]),
                    'bottleneck': nn.Sequential(
                        nn.Conv2d(4096, 512, 3, padding=1, bias=False),
                        nn.BatchNorm2d(512),
                        nn.ReLU(inplace=True)
                    )
                })
                self.decoder = nn.ModuleDict({
                    'conv1': nn.Sequential(nn.Conv2d(512, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)),
                    'conv2': nn.Sequential(nn.Conv2d(256, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True)),
                    'conv3': nn.Sequential(
                        nn.Conv2d(304, 256, 1, bias=False),
                        nn.BatchNorm2d(256),
                        nn.Conv2d(256, 256, 1, bias=False),
                        nn.BatchNorm2d(256)
                    ),
                    'conv4': nn.Conv2d(256, num_classes, 1)
                })
                self.edge = nn.ModuleDict({
                    'conv1': nn.Sequential(nn.Conv2d(256, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)),
                    'conv2': nn.Sequential(nn.Conv2d(512, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)),
                    'conv3': nn.Sequential(nn.Conv2d(1024, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)),
                    'conv4': nn.Conv2d(256, 2, 3, padding=1),
                    'conv5': nn.Conv2d(6, 2, 1)
                })
                self.fushion = nn.Sequential(
                    nn.Conv2d(1024, 256, 1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.Dropout2d(0.1),
                    nn.Conv2d(256, num_classes, 1)
                )

            def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
                downsample = None
                if stride != 1 or self.inplanes != planes * block.expansion:
                    downsample = nn.Sequential(
                        nn.Conv2d(self.inplanes, planes * block.expansion, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(planes * block.expansion)
                    )
                layers = [block(self.inplanes, planes, stride, dilation, downsample)]
                self.inplanes = planes * block.expansion
                for _ in range(1, blocks):
                    layers.append(block(self.inplanes, planes, dilation=dilation))
                return nn.Sequential(*layers)

            def forward(self, x):
                x = self.relu1(self.bn1(self.conv1(x)))
                x = self.relu2(self.bn2(self.conv2(x)))
                x = self.relu3(self.bn3(self.conv3(x)))
                x = self.maxpool(x)
                x2 = self.layer1(x)
                x3 = self.layer2(x2)
                x4 = self.layer3(x3)
                x5 = self.layer4(x4)

                stages = self.context_encoding['stages']
                stage_outs = []
                for stage_idx in range(len(stages)):
                    stage_outs.append(
                        F.interpolate(stages[stage_idx](x5), size=x5.shape[2:], mode='bilinear', align_corners=True)
                    )
                context = self.context_encoding['bottleneck'](torch.cat(stage_outs + [x5], dim=1))

                parsing_top = F.interpolate(
                    self.decoder['conv1'](context),
                    size=x2.shape[2:],
                    mode='bilinear',
                    align_corners=True,
                )
                parsing_low = self.decoder['conv2'](x2)
                parsing_features = self.decoder['conv3'](torch.cat([parsing_top, parsing_low], dim=1))
                parsing_features = self.relu(parsing_features)
                parsing_result = self.decoder['conv4'](parsing_features)

                edge1_fea = self.edge['conv1'](x2)
                edge2_fea = self.edge['conv2'](x3)
                edge3_fea = self.edge['conv3'](x4)
                edge1 = self.edge['conv4'](edge1_fea)
                edge2 = self.edge['conv4'](edge2_fea)
                edge3 = self.edge['conv4'](edge3_fea)

                edge2_fea = F.interpolate(edge2_fea, size=x2.shape[2:], mode='bilinear', align_corners=True)
                edge3_fea = F.interpolate(edge3_fea, size=x2.shape[2:], mode='bilinear', align_corners=True)
                edge2 = F.interpolate(edge2, size=x2.shape[2:], mode='bilinear', align_corners=True)
                edge3 = F.interpolate(edge3, size=x2.shape[2:], mode='bilinear', align_corners=True)
                edge_result = self.edge['conv5'](torch.cat([edge1, edge2, edge3], dim=1))
                edge_features = torch.cat([edge1_fea, edge2_fea, edge3_fea], dim=1)

                fusion_input = torch.cat([parsing_features, edge_features], dim=1)
                fusion_hidden = self.fushion[0](fusion_input)
                fusion_hidden = self.relu(self.fushion[1](fusion_hidden))
                fusion_hidden = self.fushion[2](fusion_hidden)
                fusion_result = self.fushion[3](fusion_hidden)
                return [[parsing_result, fusion_result], [edge_result]]

        self.model = SCHPNet(self.num_classes).to(self.device)
        if os.path.exists(self.model_path):
            try:
                ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
                state = ckpt.get('state_dict', ckpt)
                state = {k.replace('module.', '', 1): v for k, v in state.items()}
                missing, unexpected = self.model.load_state_dict(state, strict=False)
                loaded = len(state) - len(missing)
                log(f"SCHP loaded: {loaded}/{len(state)} keys ({len(missing)} missing)")
            except Exception as e:
                log(f"Could not load pretrained weights: {e}")
        self.model.eval()
        log("SCHP model ready")

    def _load_transformers_backend(self):
        if not self.hf_model_name:
            return False
        try:
            from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
            log(f"Loading SCHP HuggingFace model: {self.hf_model_name}")
            self.processor = AutoImageProcessor.from_pretrained(self.hf_model_name, trust_remote_code=True)
            self.model = AutoModelForSemanticSegmentation.from_pretrained(self.hf_model_name, trust_remote_code=True)
            self.model = self.model.to(self.device)
            self.model.eval()
            self.backend = "transformers"
            log("SCHP transformers backend ready")
            return True
        except Exception as e:
            log(f"Could not load transformers SCHP backend: {e}")
            self.processor = None
            self.model = None
            self.backend = "custom"
            return False

    def load(self):
        if self._load_transformers_backend():
            return self
        self._download_model()
        self._build_model()
        self.backend = "custom"
        return self

    def unload(self):
        self.model = None
        self.processor = None
        self.backend = "custom"
        free_gpu_memory()

    def _get_affine_transform(self, center, scale, output_size, inv=False):
        scale = np.asarray(scale, dtype=np.float32)
        src_w = scale[0]
        dst_w = output_size[1]
        dst_h = output_size[0]

        src_dir = np.array([0, src_w * -0.5], dtype=np.float32)
        dst_dir = np.array([0, (dst_w - 1) * -0.5], dtype=np.float32)

        src = np.zeros((3, 2), dtype=np.float32)
        dst = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = center
        src[1, :] = center + src_dir
        dst[0, :] = [(dst_w - 1) * 0.5, (dst_h - 1) * 0.5]
        dst[1, :] = np.array([(dst_w - 1) * 0.5, (dst_h - 1) * 0.5], dtype=np.float32) + dst_dir
        src[2, :] = src[1, :] + np.array([-(src[0, 1] - src[1, 1]), src[0, 0] - src[1, 0]], dtype=np.float32)
        dst[2, :] = dst[1, :] + np.array([-(dst[0, 1] - dst[1, 1]), dst[0, 0] - dst[1, 0]], dtype=np.float32)

        if inv:
            return cv2.getAffineTransform(np.float32(dst), np.float32(src))
        return cv2.getAffineTransform(np.float32(src), np.float32(dst))

    def _warp_to_schp_input(self, image_bgr):
        h, w = image_bgr.shape[:2]
        aspect_ratio = self.input_size[1] / self.input_size[0]
        center = np.array([w * 0.5, h * 0.5], dtype=np.float32)
        box_w = w - 1
        box_h = h - 1
        if box_w > aspect_ratio * box_h:
            box_h = box_w / aspect_ratio
        elif box_w < aspect_ratio * box_h:
            box_w = box_h * aspect_ratio
        scale = np.array([box_w, box_h], dtype=np.float32)
        trans = self._get_affine_transform(center, scale, self.input_size)
        warped = cv2.warpAffine(
            image_bgr,
            trans,
            (int(self.input_size[1]), int(self.input_size[0])),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return warped, center, scale

    def _transform_logits_back(self, logits, center, scale, width, height):
        trans = self._get_affine_transform(center, scale, self.input_size, inv=True)
        channels = logits.shape[2]
        restored = []
        for channel_idx in range(channels):
            restored.append(
                cv2.warpAffine(
                    logits[:, :, channel_idx],
                    trans,
                    (int(width), int(height)),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            )
        return np.stack(restored, axis=2)

    def parse(self, image):
        if self.model is None:
            self.load()
        if self.model is None:
            raise RuntimeError("SCHP model could not be loaded")

        h, w = image.shape[:2]

        if self.backend == "transformers":
            if self.processor is None or self.model is None:
                raise RuntimeError("SCHP transformers backend selected but not initialized")
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                output = self.model(**inputs)
                logits = getattr(output, "parsing_logits", None)
                if logits is None:
                    logits = output.logits
                logits = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
                parse_map = logits.argmax(dim=1).squeeze(0).cpu().numpy()
            return parse_map.astype(np.uint8)

        img_bgr = image[:, :, ::-1].copy()
        img_warped, center, scale = self._warp_to_schp_input(img_bgr)
        img_tensor = img_warped.astype(np.float32) / 255.0
        img_tensor = (img_tensor - np.array([0.406, 0.456, 0.485], dtype=np.float32)) / np.array([0.225, 0.224, 0.229], dtype=np.float32)
        img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            output = self.model(img_tensor)
            fusion_logits = output[0][-1]
            fusion_logits = F.interpolate(fusion_logits, size=self.input_size, mode='bilinear', align_corners=True)
            fusion_logits = fusion_logits.squeeze(0).permute(1, 2, 0).cpu().numpy()

        logits = self._transform_logits_back(fusion_logits, center, scale, w, h)
        parse_map = np.argmax(logits, axis=2)
        return parse_map.astype(np.uint8)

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
    """Hand detection using MediaPipe or fallback."""
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    def __init__(self, device=DEVICE):
        self.device = device
        self.mp_hands = None
        self.hands = None

    def load(self):
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
            log("MediaPipe Hands loaded")
        except Exception as e:
            log(f"MediaPipe not available: {e}")
            log("Using fallback hand detection.")
        return self

    def unload(self):
        if self.hands:
            self.hands.close()
        self.hands = None
        self.mp_hands = None
        free_gpu_memory()

    def _landmarks_to_mask(self, landmarks, shape):
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = landmarks.astype(np.int32)

        palm_w = float(np.linalg.norm(landmarks[5] - landmarks[17])) if len(landmarks) > 17 else 30.0
        thickness = max(1, int(palm_w * 0.10))
        radius = max(1, int(palm_w * 0.08))

        for a, b in self.HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, thickness)

        for p in pts:
            cv2.circle(mask, tuple(p), radius, 255, -1)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _fallback_hands(self, image, keypoints=None, parse_map=None):
        h, w = image.shape[:2]
        hands_data = {"left_hand": None, "right_hand": None, "masks": {}}
        if keypoints is None or len(keypoints) < 11:
            return hands_data

        for side, wrist_idx, shoulder_idx, parse_label in [
            ("left_hand", 9, 5, 14),
            ("right_hand", 10, 6, 15),
        ]:
            wrist = keypoints[wrist_idx]
            shoulder = keypoints[shoulder_idx]
            if wrist[0] <= 0 or wrist[1] <= 0:
                continue

            mask = np.zeros((h, w), dtype=np.uint8)
            if parse_map is not None:
                arm_mask = (parse_map == parse_label).astype(np.uint8) * 255
                arm_vec = wrist.astype(np.float32) - shoulder.astype(np.float32)
                denom = float(np.dot(arm_vec, arm_vec))
                if denom > 1.0 and np.sum(arm_mask > 0) > 0:
                    ys, xs = np.where(arm_mask > 0)
                    points = np.stack([xs, ys], axis=1).astype(np.float32)
                    rel = points - shoulder[None, :]
                    t = np.sum(rel * arm_vec[None, :], axis=1) / denom
                    keep = t >= 0.78
                    mask[ys[keep], xs[keep]] = 255

            if np.sum(mask > 0) == 0:
                rx = max(4, int(w * 0.015))
                ry = max(4, int(h * 0.018))
                center = (int(wrist[0]), int(wrist[1]))
                cv2.ellipse(mask, center, (rx, ry), 0, 0, 360, 255, -1)

            hands_data["masks"][side] = mask
        return hands_data

    def extract(self, image, keypoints=None, parse_map=None):
        if self.hands is None:
            self.load()
        if self.hands is None:
            return self._fallback_hands(image, keypoints, parse_map=parse_map)
        h, w = image.shape[:2]
        results = self.hands.process(image)
        hands_data = {"left_hand": None, "right_hand": None, "masks": {}}
        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label.lower().replace(" ", "_")
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append([lm.x * w, lm.y * h])
                landmarks = np.array(landmarks)
                hands_data[hand_label] = landmarks
                mask = self._landmarks_to_mask(landmarks, (h, w))
                hands_data["masks"][hand_label] = mask
        if len(hands_data["masks"]) < 2 and keypoints is not None:
            fallback = self._fallback_hands(image, keypoints, parse_map=parse_map)
            for key, mask in fallback["masks"].items():
                if key not in hands_data["masks"]:
                    hands_data["masks"][key] = mask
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
