"""
IDM-VTON Inference Engine (South-Asia Upgrade)
================================================
Core IDM-VTON UNet unchanged. Upgrades:
  - External preprocessing bundle (DWPose, Mask2Former dual-mask)
  - DINOv2 multi-scale garment tokens (replaces CLIP Vision for IP-Adapter)
  - PuLID identity injection with spatial face mask
  - Multi-stage garment token injection in U-Net cross-attention
"""

from contextlib import contextmanager
import gc
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.config import settings
from app.models.dinov2_garment_encoder import DINOv2GarmentEncoder
from app.models.unet_garment_injection import GarmentInjectionManager
from app.models.vton_types import PreprocessingBundle, VTONEngineOutput
from app.utils.job_logger import current_job_logger

VENDOR_ROOT = Path(__file__).resolve().parent.parent / "third_party" / "idm_vton"

CATEGORY_PROMPTS = {
    "upper_body": "upper body garment",
    "lower_body": "pants",
    "dresses": "dress",
    "saree": "saree with pallu and drape",
    "lehenga": "lehenga choli with dupatta",
}


def _ensure_vendor_path():
    vendor = str(VENDOR_ROOT)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


def _ensure_unet_safetensors(model_path: str) -> None:
    """
    Convert the 12 GB UNet pickle weights to safetensors once.

    diffusion_pytorch_model.bin is extremely slow on cloud disks; safetensors
    loads in minutes instead of appearing hung for 30+ minutes.
    """
    unet_dir = Path(model_path) / "unet"
    bin_path = unet_dir / "diffusion_pytorch_model.bin"
    st_path = unet_dir / "diffusion_pytorch_model.safetensors"

    if st_path.exists() or not bin_path.exists():
        return

    print(
        "⚡ Converting UNet weights .bin → .safetensors (one-time, ~5–10 min)...",
        flush=True,
    )
    from safetensors.torch import save_file

    state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
    save_file(state_dict, st_path)
    del state_dict
    print("✅ UNet safetensors ready — reload will be much faster", flush=True)


@contextmanager
def _vendor_cwd():
    prev = os.getcwd()
    try:
        os.chdir(VENDOR_ROOT)
        yield
    finally:
        os.chdir(prev)


class IDMVTONEngine:
    """Singleton engine wrapping IDM-VTON with DINOv2 + PuLID upgrades."""

    _instance: Optional["IDMVTONEngine"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32
        self.loaded = False
        self.pipe = None
        self.dinov2_encoder: Optional[DINOv2GarmentEncoder] = None
        self.garment_injection: Optional[GarmentInjectionManager] = None
        self._clip_image_encoder = None  # kept only as fallback
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def _resolve_model_path(self) -> str:
        path = settings.IDM_VTON_MODEL_PATH or str(settings.MODELS_DIR / "idm-vton")
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = settings.PROJECT_DIR / resolved
        if resolved.exists():
            return str(resolved.resolve())
        fallback = settings.MODELS_DIR / "idm-vton"
        if fallback.exists():
            return str(fallback.resolve())
        return "yisol/IDM-VTON"

    def load(self):
        if self.loaded:
            return

        _ensure_vendor_path()
        with _vendor_cwd():
            print("📦 Importing IDM-VTON modules...", flush=True)
            from diffusers import AutoencoderKL, DDPMScheduler
            from transformers import (
                AutoTokenizer,
                CLIPImageProcessor,
                CLIPTextModel,
                CLIPTextModelWithProjection,
                CLIPVisionModelWithProjection,
            )
            from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
            from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
            from src.unet_hacked_tryon import UNet2DConditionModel
            print("✅ IDM-VTON modules imported", flush=True)

            model_path = self._resolve_model_path()
            print(f"📥 Loading IDM-VTON weights from {model_path}...", flush=True)
            _ensure_unet_safetensors(model_path)

            load_kwargs = {
                "torch_dtype": self.dtype,
                "low_cpu_mem_usage": True,
                "use_safetensors": True,
            }

            def _load_to_gpu(loader_cls, subfolder, label):
                """
                Load a sub-model and immediately move it to the GPU.

                The stock loader built every sub-model in CPU RAM first (~27 GB
                combined) and only moved to GPU after assembling the pipeline —
                that spike is what got OOM-killed on this 31 GB box. Moving each
                module to the GPU as it loads keeps the CPU peak to one module.
                """
                print(f"   → {label}...", flush=True)
                module = loader_cls.from_pretrained(
                    model_path, subfolder=subfolder, **load_kwargs,
                )
                module.requires_grad_(False)
                module.to(self.device)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return module

            unet = _load_to_gpu(UNet2DConditionModel, "unet", "UNet")
            unet_encoder = _load_to_gpu(UNet2DConditionModel_ref, "unet_encoder", "UNet encoder")
            vae = _load_to_gpu(AutoencoderKL, "vae", "VAE")
            # CLIP Vision kept as fallback only — DINOv2 is primary garment encoder
            self._clip_image_encoder = _load_to_gpu(
                CLIPVisionModelWithProjection, "image_encoder", "CLIP image encoder"
            )
            text_encoder_one = _load_to_gpu(CLIPTextModel, "text_encoder", "Text encoder 1")
            text_encoder_two = _load_to_gpu(
                CLIPTextModelWithProjection, "text_encoder_2", "Text encoder 2"
            )
            print("   → Tokenizers + scheduler...", flush=True)
            tokenizer_one = AutoTokenizer.from_pretrained(
                model_path, subfolder="tokenizer", use_fast=False,
            )
            tokenizer_two = AutoTokenizer.from_pretrained(
                model_path, subfolder="tokenizer_2", use_fast=False,
            )
            noise_scheduler = DDPMScheduler.from_pretrained(model_path, subfolder="scheduler")

            print("   → Assembling pipeline...", flush=True)
            # All heavy sub-models are already on GPU; from_pretrained here only
            # wires the passed components (no extra CPU-RAM weight load).
            self.pipe = TryonPipeline.from_pretrained(
                model_path,
                unet=unet,
                vae=vae,
                feature_extractor=CLIPImageProcessor(),
                text_encoder=text_encoder_one,
                text_encoder_2=text_encoder_two,
                tokenizer=tokenizer_one,
                tokenizer_2=tokenizer_two,
                scheduler=noise_scheduler,
                image_encoder=self._clip_image_encoder,
                torch_dtype=self.dtype,
            )
            self.pipe.unet_encoder = unet_encoder
            print("   → Ensuring pipeline on GPU...", flush=True)
            self.pipe.to(self.device)
            self.pipe.unet_encoder.to(self.device)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if settings.ENABLE_XFORMERS:
                try:
                    self.pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass
            if settings.ENABLE_VAE_SLICING:
                try:
                    self.pipe.enable_vae_slicing()
                except Exception:
                    pass

            # Optional DINOv2 + multi-stage injection (disabled by default for stability)
            ip_dim = getattr(self.pipe.unet.config, "encoder_hid_dim", None) or 1280
            cross_dim = self.pipe.unet.config.cross_attention_dim
            self.dinov2_encoder = None
            self.garment_injection = None
            if settings.ENABLE_DINOV2_GARMENT:
                self.dinov2_encoder = DINOv2GarmentEncoder(
                    ip_adapter_dim=ip_dim,
                    injection_dim=cross_dim,
                    device=self.device,
                )
            if settings.ENABLE_GARMENT_INJECTION and self.dinov2_encoder is not None:
                self.garment_injection = GarmentInjectionManager(
                    self.pipe.unet, hidden_dim=cross_dim
                )

        self.loaded = True
        jlog = current_job_logger()
        if jlog:
            jlog.info(
                f"IDM-VTON loaded | ip_adapter_dim={ip_dim} cross_attention_dim={cross_dim}"
            )
        print("✅ IDM-VTON engine loaded")

    def _encode_garment_for_ip_adapter(
        self,
        garment_image: Image.Image,
        batch_size: int,
    ) -> torch.Tensor:
        """
        DINOv2 multi-scale patch tokens for IP-Adapter (before encoder_hid_proj).
        Falls back to CLIP Vision hidden states if DINOv2 unavailable.
        """
        pos, neg, inj = None, None, None
        if self.dinov2_encoder is not None:
            pos, neg, inj = self.dinov2_encoder.encode_garment(garment_image, num_images_per_prompt=1)

        if pos is not None:
            # IP-Adapter Resampler.proj_in expects embedding_dim=1280 (NOT 2048)
            tokens = pos
            jlog = current_job_logger()
            if jlog:
                jlog.debug(
                    f"DINOv2 IP-Adapter tokens shape={tuple(tokens.shape)} "
                    f"injection shape={tuple(inj.shape) if inj is not None else None}"
                )
            if self.pipe.do_classifier_free_guidance:
                tokens = torch.cat([neg, pos], dim=0)
            if self.garment_injection is not None and inj is not None:
                self.garment_injection.set_garment_tokens(inj)
            return tokens.to(self.pipe.unet.dtype)

        # CLIP fallback — returns hidden states before projection (pipeline applies proj)
        output_hidden_state = True
        image_embeds, negative_image_embeds = self.pipe.encode_image(
            garment_image, self.device, 1, output_hidden_state
        )
        if self.pipe.do_classifier_free_guidance:
            return torch.cat([negative_image_embeds, image_embeds])
        return image_embeds

    def generate(
        self,
        person_image: Image.Image,
        garment_image: Image.Image,
        preprocessing: PreprocessingBundle,
        category: str = "upper_body",
        num_inference_steps: int = 30,
        guidance_scale: float = 2.0,
        seed: int = 42,
        width: int = 768,
        height: int = 1024,
        garment_description: str = "",
        pulid_encoder=None,
        progress_callback=None,
    ) -> VTONEngineOutput:
        """Run IDM-VTON with precomputed South-Asia preprocessing bundle."""
        if not self.loaded:
            self.load()

        _ensure_vendor_path()

        garment_des = (garment_description or "").strip()
        if not garment_des:
            garment_des = CATEGORY_PROMPTS.get(category, "garment")

        garm_img = garment_image.convert("RGB").resize((width, height))
        human_img = person_image.convert("RGB").resize((width, height))

        # Use DWPose-conditioned DensePose from preprocessing (not legacy OpenPose)
        pose_img = preprocessing.densepose
        mask = preprocessing.inpaint_mask
        mask_gray = preprocessing.mask_gray
        model_parse_full = preprocessing.semantic_mask

        debug_images = dict(preprocessing.debug_images)
        debug_images["openpose_skeleton"] = preprocessing.dwpose_skeleton  # API compat alias

        prompt = (
            "model is wearing one single " + garment_des
            + ", faithfully preserving the garment's exact color, fabric texture, "
            "print, artwork, embroidery, text and logo placement, "
            "exact product neckline/collar shape, correct full garment length and fit"
        )
        negative_prompt = (
            "monochrome, lowres, bad anatomy, worst quality, low quality, "
            "blurry, distorted, deformed, ashy skin, wrong skin tone, tattoo, "
            "body art, ink on skin, layered clothing, undershirt, duplicate garment, "
            "double collar, extra collar, double hem, extra hem, duplicate sleeves, "
            "invented logo, altered logo, misplaced print, warped text, "
            "cropped jacket, tiny garment, short hem, wrong neckline, "
            "crew neck on high collar garment, exposed midriff under jacket"
        )
        garment_des_lower = garment_des.lower()
        if any(cue in garment_des_lower for cue in ("short sleeve", "half sleeve", "sleeveless")):
            negative_prompt += ", long sleeves, full sleeves"
        elif any(cue in garment_des_lower for cue in ("long sleeve", "full sleeve")):
            negative_prompt += ", short sleeves, sleeveless"

        # PuLID: inject face identity with spatial mask before denoising
        pulid_processors = None
        if settings.ENABLE_PULID and pulid_encoder is not None and pulid_encoder.available:
            identity, face_bbox = pulid_encoder.extract_face(human_img)
            if identity is not None and face_bbox is not None:
                try:
                    pulid_processors = pulid_encoder.apply_to_unet(
                        self.pipe.unet, identity, face_bbox, (width, height)
                    )
                    print("   ✅ PuLID identity wired into U-Net")
                    jlog = current_job_logger()
                    if jlog:
                        jlog.info("PuLID identity wired into U-Net")
                except Exception as e:
                    print(f"   ⚠️ PuLID skipped ({e}) — continuing without identity injection")
                    jlog = current_job_logger()
                    if jlog:
                        jlog.warning(f"PuLID skipped: {e}")
                    pulid_processors = None

        if self.garment_injection is not None:
            self.garment_injection.enable()

        # Monkey-patch IP-Adapter path to use DINOv2 tokens instead of CLIP Vision
        original_prepare = self.pipe.prepare_ip_adapter_image_embeds
        dinov2_embeds_holder = {"embeds": None}

        def _dinov2_prepare(ip_adapter_image, device, num_images_per_prompt):
            embeds = self._encode_garment_for_ip_adapter(garm_img, num_images_per_prompt)
            dinov2_embeds_holder["embeds"] = embeds
            return embeds

        if self.dinov2_encoder is not None and self.dinov2_encoder.available:
            self.pipe.prepare_ip_adapter_image_embeds = _dinov2_prepare

        try:
            with _vendor_cwd():
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    (
                        prompt_embeds,
                        negative_prompt_embeds,
                        pooled_prompt_embeds,
                        negative_pooled_prompt_embeds,
                    ) = self.pipe.encode_prompt(
                        prompt,
                        num_images_per_prompt=1,
                        do_classifier_free_guidance=True,
                        negative_prompt=negative_prompt,
                    )

                    cloth_prompt = (
                        "a product photo of the exact " + garment_des
                        + ", preserve every original logo, print, artwork, text, "
                        "seam and fabric detail in its original position"
                    )
                    (prompt_embeds_c, _, _, _) = self.pipe.encode_prompt(
                        cloth_prompt,
                        num_images_per_prompt=1,
                        do_classifier_free_guidance=False,
                        negative_prompt=negative_prompt,
                    )

                    pose_tensor = self.tensor_transform(pose_img).unsqueeze(0).to(self.device, self.dtype)
                    garm_tensor = self.tensor_transform(garm_img).unsqueeze(0).to(self.device, self.dtype)
                    generator = torch.Generator(self.device).manual_seed(seed)

                    def _step_progress(pipe, step_index, timestep, callback_kwargs):
                        step = step_index + 1
                        if step == 1 or step % 10 == 0 or step == num_inference_steps:
                            msg = f"denoising step {step}/{num_inference_steps}"
                            print(f"[VTON] stage=4 {msg}", flush=True)
                            if progress_callback is not None:
                                try:
                                    progress_callback(msg)
                                except Exception:
                                    pass
                        return callback_kwargs

                    if hasattr(self.pipe, "set_progress_bar_config"):
                        self.pipe.set_progress_bar_config(disable=True)

                    result = self.pipe(
                        prompt_embeds=prompt_embeds.to(self.device, self.dtype),
                        negative_prompt_embeds=negative_prompt_embeds.to(self.device, self.dtype),
                        pooled_prompt_embeds=pooled_prompt_embeds.to(self.device, self.dtype),
                        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds.to(self.device, self.dtype),
                        num_inference_steps=num_inference_steps,
                        generator=generator,
                        strength=1.0,
                        pose_img=pose_tensor,
                        text_embeds_cloth=prompt_embeds_c.to(self.device, self.dtype),
                        cloth=garm_tensor,
                        mask_image=mask,
                        image=human_img,
                        height=height,
                        width=width,
                        ip_adapter_image=garm_img,
                        guidance_scale=guidance_scale,
                        callback_on_step_end=_step_progress,
                    )[0]

        finally:
            self.pipe.prepare_ip_adapter_image_embeds = original_prepare
            if self.garment_injection is not None:
                self.garment_injection.disable()
            # Restore original attention processors after PuLID
            if pulid_processors:
                for name, proc in pulid_processors.items():
                    for n, m in self.pipe.unet.named_modules():
                        if n == name and hasattr(m, "processor"):
                            object.__setattr__(m, "processor", proc)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if isinstance(result, list):
            result = result[0]

        return VTONEngineOutput(
            image=result,
            model_parse=model_parse_full,
            debug_images=debug_images,
            preprocessing=preprocessing,
        )

    def cleanup(self):
        self.pipe = None
        self.dinov2_encoder = None
        self.garment_injection = None
        self._clip_image_encoder = None
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
