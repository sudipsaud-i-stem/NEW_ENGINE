"""
DINOv2 Garment Encoder
=======================
Replaces CLIP Vision for garment IP-Adapter conditioning.

Multi-scale patch tokens capture micro-textures (Zari, block prints, embroidery)
that CLIP's global CLS token blurs away on South Asian textiles.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from app.config import settings


# ViT-L/14 block indices for multi-scale texture capture
DINOV2_LAYERS = [6, 12, 18, 23]
DINOV2_PATCH_DIM = 1024  # dinov2_vitl14 hidden size


class GarmentTokenProjector(nn.Module):
    """Project DINOv2 patch tokens → IDM-VTON cross-attention hidden dim."""

    def __init__(self, in_dim: int = DINOV2_PATCH_DIM, out_dim: int = 2048, num_tokens: int = 16):
        super().__init__()
        self.out_dim = out_dim
        self.num_tokens = num_tokens
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.token_pool = nn.AdaptiveAvgPool1d(num_tokens)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        patch_tokens: (B, N_patches, in_dim) from one or concatenated layers
        Returns: (B, num_tokens, out_dim)
        """
        x = self.proj(patch_tokens)
        x = x.transpose(1, 2)  # (B, out_dim, N)
        x = self.token_pool(x)
        return x.transpose(1, 2)  # (B, num_tokens, out_dim)


class DINOv2GarmentEncoder:
    """
    Extract multi-scale DINOv2 patch tokens and project for U-Net cross-attention.
    IP-Adapter Resampler expects encoder_hid_dim (1280); injection hooks use 2048.
    """

    def __init__(
        self,
        ip_adapter_dim: int = 1280,
        injection_dim: int = 2048,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if settings.MIXED_PRECISION == "fp16" else torch.float32
        self.ip_adapter_dim = ip_adapter_dim
        self.injection_dim = injection_dim
        self.backbone = None
        self.ip_projector = GarmentTokenProjector(out_dim=ip_adapter_dim)
        self.injection_projector = GarmentTokenProjector(out_dim=injection_dim)
        self.ip_projector.eval()
        self.injection_projector.eval()
        self.transform = transforms.Compose([
            transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._load()

    def _load(self):
        try:
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vitl14",
                pretrained=True,
            )
            self.backbone.eval().to(self.device, self.dtype)
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            print("✅ DINOv2 ViT-L/14 garment encoder loaded")
            self.ip_projector.to(self.device, self.dtype)
            self.injection_projector.to(self.device, self.dtype)
        except Exception as e:
            print(f"⚠️ DINOv2 load failed ({e}) — garment encoding will use CLIP fallback")
            self.backbone = None

    @property
    def available(self) -> bool:
        return self.backbone is not None

    def _extract_layer_tokens(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Hook intermediate blocks for multi-scale patch tokens (not CLS-only)."""
        tokens_per_layer = []
        hooks = []

        def make_hook(idx):
            def hook(module, inp, out):
                # out: (B, N+1, dim) — skip CLS at index 0
                tokens_per_layer.append(out[:, 1:, :].detach())
            return hook

        for layer_idx in DINOV2_LAYERS:
            block = self.backbone.blocks[layer_idx]
            hooks.append(block.register_forward_hook(make_hook(layer_idx)))

        with torch.no_grad():
            self.backbone(x)

        for h in hooks:
            h.remove()

        return tokens_per_layer

    def encode_garment(
        self,
        garment_image: Image.Image,
        num_images_per_prompt: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (ip_adapter_tokens, ip_neg_tokens, injection_tokens).
        ip_* shape: (B, num_tokens, ip_adapter_dim=1280) for Resampler.proj_in
        injection shape: (B, num_tokens, cross_attention_dim=2048) for U-Net hooks
        """
        if self.backbone is None:
            return None, None, None

        img = garment_image.convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device, self.dtype)

        layer_tokens = self._extract_layer_tokens(tensor)
        combined = torch.cat(layer_tokens, dim=1)
        ip_tokens = self.ip_projector(combined.to(self.device, self.dtype))
        inj_tokens = self.injection_projector(combined.to(self.device, self.dtype))

        if num_images_per_prompt > 1:
            ip_tokens = ip_tokens.repeat_interleave(num_images_per_prompt, dim=0)
            inj_tokens = inj_tokens.repeat_interleave(num_images_per_prompt, dim=0)

        uncond = torch.zeros_like(ip_tokens)
        return ip_tokens, uncond, inj_tokens

    def cleanup(self):
        self.backbone = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
