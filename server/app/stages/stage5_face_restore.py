"""
Stage 5: Face Restoration (CodeFormer)
========================================
CodeFormer with fidelity_weight=0.5 preserves natural South Asian skin texture
and avoids the plastic look GFPGAN often produces on brown skin tones.
"""

import cv2
import torch
import numpy as np
from PIL import Image
from typing import Dict, Optional

from app.config import settings
from app.utils.face_utils import FaceUtils
from app.utils.model_paths import resolve_model_file


class FaceRestorer:
    """
    Restores face identity after VTON using CodeFormer.
    fidelity_weight=0.5 balances identity recovery vs texture preservation.
    """

    FIDELITY_WEIGHT = 0.5  # Strict: prevents plasticizing South Asian skin

    def __init__(self, method: str = "codeformer"):
        self.method = method
        self.codeformer_net = None
        self.face_helper = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._init_models()

    def _init_models(self):
        self._init_codeformer()

    def _init_codeformer(self):
        """Initialize CodeFormer with fidelity_weight=0.5."""
        model_path = resolve_model_file(
            settings.CODE_FORMER_MODEL_PATH,
            settings.MODELS_DIR,
            "codeformer.pth",
        )
        if not model_path.exists():
            print(f"⚠️ CodeFormer weights not found at {model_path}")
            return

        try:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
            from basicsr.utils.download_util import load_file_from_url
            from codeformer.basicsr.archs.codeformer_arch import CodeFormer

            self.face_helper = FaceRestoreHelper(
                upscale_factor=1,
                face_size=512,
                crop_ratio=(1, 1),
                det_model="retinaface_resnet50",
                save_ext="png",
                use_parse=True,
                device=self.device,
            )

            self.codeformer_net = CodeFormer(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=["32", "64", "128", "256"],
            ).to(self.device)

            checkpoint = torch.load(model_path, map_location=self.device)
            if "params_ema" in checkpoint:
                self.codeformer_net.load_state_dict(checkpoint["params_ema"])
            else:
                self.codeformer_net.load_state_dict(checkpoint)
            self.codeformer_net.eval()
            print(f"✅ CodeFormer initialized (fidelity_weight={self.FIDELITY_WEIGHT})")

        except ImportError:
            print("⚠️ CodeFormer not available — pip install codeformer facexlib")
        except Exception as e:
            print(f"⚠️ CodeFormer init failed: {e}")

    @property
    def is_available(self) -> bool:
        return self.codeformer_net is not None

    def restore(
        self,
        original_face: Image.Image,
        tryon_result: Image.Image,
        similarity_threshold: float = 0.92,
    ) -> Image.Image:
        if not self.is_available:
            return tryon_result

        if original_face.size != tryon_result.size:
            original_face = original_face.resize(tryon_result.size, Image.LANCZOS)

        orig_array = np.array(original_face)
        result_array = np.array(tryon_result)

        orig_faces = self._detect_faces(orig_array)
        result_faces = self._detect_faces(result_array)

        if not orig_faces or not result_faces:
            return tryon_result

        similarity = self._calculate_face_similarity(orig_faces[0], result_faces[0])
        if similarity >= similarity_threshold:
            return tryon_result

        restored = self._apply_codeformer(result_array, result_faces[0]["bbox"])
        return Image.fromarray(restored)

    def _apply_codeformer(self, image: np.ndarray, bbox: tuple) -> np.ndarray:
        x, y, w, h = bbox
        face_crop = image[y:y + h, x:x + w]

        try:
            if self.face_helper is not None:
                # Full CodeFormer pipeline via FaceRestoreHelper
                img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                self.face_helper.clean_all()
                self.face_helper.read_image(img_bgr)
                self.face_helper.get_face_landmarks_5(only_center_face=True)
                self.face_helper.align_warp_face()

                for aligned_face in self.face_helper.cropped_faces:
                    face_tensor = (
                        torch.from_numpy(aligned_face.astype(np.float32) / 255.0)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(self.device)
                    )
                    with torch.no_grad():
                        output = self.codeformer_net(
                            face_tensor,
                            w=self.FIDELITY_WEIGHT,
                            adain=True,
                        )[0]
                    restored = (
                        output.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255
                    ).astype(np.uint8)
                    self.face_helper.add_restored_face(restored)

                self.face_helper.get_inverse_affine(None)
                return cv2.cvtColor(
                    self.face_helper.paste_faces_to_input_image(upsample_img=None),
                    cv2.COLOR_BGR2RGB,
                )
        except Exception as e:
            print(f"CodeFormer restoration failed: {e}")

        return self._blend_face_simple(image, bbox, face_crop)

    def _blend_face_simple(self, image: np.ndarray, bbox: tuple, face_crop: np.ndarray) -> np.ndarray:
        x, y, w, h = bbox
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        mask_3 = np.stack([mask] * 3, axis=-1)
        roi = image[y:y + h, x:x + w].astype(np.float32)
        blended = (face_crop.astype(np.float32) * mask_3 + roi * (1 - mask_3)).astype(np.uint8)
        out = image.copy()
        out[y:y + h, x:x + w] = blended
        return out

    def _detect_faces(self, image: np.ndarray) -> list:
        faces = []
        for x, y, w, h in FaceUtils.detect_face_bboxes(image):
            faces.append({"bbox": (x, y, w, h), "image": image[y:y + h, x:x + w]})
        return faces

    def _calculate_face_similarity(self, face1: Dict, face2: Dict) -> float:
        img1 = cv2.resize(face1["image"], (64, 64))
        img2 = cv2.resize(face2["image"], (64, 64))
        g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        mse = np.mean((g1 - g2) ** 2)
        return float(max(0, 1.0 - mse))

    def cleanup(self):
        self.codeformer_net = None
        self.face_helper = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
