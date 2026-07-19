"""Visualize IDM-VTON preprocessing outputs."""

import cv2
import numpy as np
from PIL import Image
from typing import Dict

# Distinct colors per parsing label
PARSE_PALETTE = np.array([
    [0, 0, 0],       # 0 background
    [128, 0, 0],     # 1 hat
    [255, 0, 0],     # 2 hair
    [0, 85, 0],      # 3 sunglasses
    [170, 0, 51],    # 4 upper_clothes
    [255, 85, 0],    # 5 skirt
    [0, 0, 85],      # 6 pants
    [0, 119, 221],   # 7 dress
    [85, 85, 0],     # 8 belt
    [0, 85, 85],     # 9 left_shoe
    [85, 0, 85],     # 10 right_shoe
    [204, 0, 0],     # 11 head
    [0, 204, 0],     # 12 left_leg
    [0, 0, 204],     # 13 right_leg
    [255, 255, 0],   # 14 left_arm
    [0, 255, 255],   # 15 right_arm
    [255, 0, 255],   # 16 bag
    [255, 204, 204], # 17 scarf
    [255, 128, 128], # 18 neck
], dtype=np.uint8)

# OpenPose-18 body connections
POSE_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13),
]


def parsing_to_color(parse_image: Image.Image) -> Image.Image:
    """Color-coded human parsing map."""
    arr = np.array(parse_image.convert("L"))
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(min(len(PARSE_PALETTE), 19)):
        rgb[arr == i] = PARSE_PALETTE[i]
    return Image.fromarray(rgb)


def draw_openpose_skeleton(
    keypoints: dict,
    width: int,
    height: int,
    src_w: int = 384,
    src_h: int = 512,
) -> Image.Image:
    """Draw OpenPose skeleton from IDM-VTON keypoints."""
    pts = np.array(keypoints.get("pose_keypoints_2d", []), dtype=np.float32)
    if len(pts) < 18:
        return Image.new("RGB", (width, height), (0, 0, 0))

    pts = pts.reshape(-1, 2).copy()
    pts[:, 0] *= width / src_w
    pts[:, 1] *= height / src_h

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for i, j in POSE_PAIRS:
        if i >= len(pts) or j >= len(pts):
            continue
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        if x1 <= 1 and y1 <= 1:
            continue
        if x2 <= 1 and y2 <= 1:
            continue
        cv2.line(
            canvas,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 128),
            3,
            cv2.LINE_AA,
        )

    for i, (x, y) in enumerate(pts[:18]):
        if x > 1 and y > 1:
            cv2.circle(canvas, (int(x), int(y)), 5, (255, 255, 0), -1, cv2.LINE_AA)

    return Image.fromarray(canvas)


def overlay_pose_on_person(person: Image.Image, skeleton: Image.Image, alpha: float = 0.55) -> Image.Image:
    """OpenPose skeleton overlaid on person photo."""
    person = person.convert("RGB")
    sk = skeleton.resize(person.size, Image.LANCZOS)
    p = np.array(person, dtype=np.float32)
    s = np.array(sk, dtype=np.float32)
    mask = (s.sum(axis=2) > 10).astype(np.float32)[..., np.newaxis]
    out = p * (1 - mask * alpha) + s * (mask * alpha)
    return Image.fromarray(out.astype(np.uint8))
