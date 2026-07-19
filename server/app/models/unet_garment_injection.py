"""
U-Net Multi-Stage Garment Injection
====================================
Injects DINOv2 garment tokens at down-, mid-, and up-sampling cross-attention
blocks instead of only the mid-block IP-Adapter path.
"""

from typing import List, Optional

import torch

from app.utils.job_logger import current_job_logger


def _expand_tokens_for_cfg(tokens: torch.Tensor, target_batch: int) -> torch.Tensor:
    """
    Match token batch to encoder_hidden_states under classifier-free guidance.
    Batch 1 + target 2 → [zeros, tokens] so identity/garment only affects cond pass.
    """
    if tokens.shape[0] == target_batch:
        return tokens
    if tokens.shape[0] == 1 and target_batch == 2:
        return torch.cat([torch.zeros_like(tokens), tokens], dim=0)
    if tokens.shape[0] == 1:
        return tokens.expand(target_batch, -1, -1)
    if tokens.shape[0] * 2 == target_batch:
        return torch.cat([torch.zeros_like(tokens), tokens], dim=0)
    return tokens


class GarmentInjectionManager:
    """
    Registers forward hooks on U-Net cross-attention to append garment tokens
    at multiple decoder/encoder stages for fine texture fidelity.
    """

    def __init__(self, unet, hidden_dim: int = 2048):
        self.unet = unet
        self.hidden_dim = hidden_dim
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._garment_tokens: Optional[torch.Tensor] = None
        self._active = False

    def set_garment_tokens(self, tokens: torch.Tensor):
        """tokens: (B, N, hidden_dim) — projected DINOv2 garment features."""
        self._garment_tokens = tokens

    def enable(self):
        if self._active:
            return
        self._register_hooks()
        self._active = True

    def disable(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self._active = False
        self._garment_tokens = None

    def _register_hooks(self):
        """
        Hook BasicTransformerBlock (not attn2).

        attn2 forward_pre_hook receives query hidden_states as args[0] (320/640/1280
        channels), not encoder_hidden_states — concatenating there caused 640 vs 2048.
        """
        for name, module in self.unet.named_modules():
            if module.__class__.__name__ != "BasicTransformerBlock":
                continue
            if getattr(module, "attn2", None) is None:
                continue
            handle = module.register_forward_pre_hook(
                self._make_injection_hook(name),
                with_kwargs=True,
            )
            self.hooks.append(handle)

    def _make_injection_hook(self, block_name: str):
        def hook(module, args, kwargs):
            if self._garment_tokens is None:
                return args, kwargs

            encoder_hidden_states = kwargs.get("encoder_hidden_states")
            if encoder_hidden_states is None:
                return args, kwargs

            tokens = self._garment_tokens.to(
                device=encoder_hidden_states.device,
                dtype=encoder_hidden_states.dtype,
            )
            tokens = _expand_tokens_for_cfg(tokens, encoder_hidden_states.shape[0])

            target_dim = encoder_hidden_states.shape[-1]
            if tokens.shape[-1] != target_dim:
                jlog = current_job_logger()
                if jlog:
                    jlog.warning(
                        f"Garment injection skipped at {block_name}: "
                        f"token dim {tokens.shape[-1]} != encoder dim {target_dim}"
                    )
                return args, kwargs

            kwargs["encoder_hidden_states"] = torch.cat(
                [encoder_hidden_states, tokens], dim=1
            )
            return args, kwargs

        return hook


class PuLIDSpatialAttentionProcessor:
    """
    PuLID identity injection with spatial face mask.

    Face embeddings from InsightFace are injected into cross-attention, but
    attention weights are masked to the face bounding box so identity does not
    leak into garment colors (critical for Saree/Lehenga hue fidelity).
    """

    def __init__(self, identity_dim: int = 512, cross_dim: int = 2048):
        self.identity_dim = identity_dim
        self.cross_dim = cross_dim
        self.identity_proj = torch.nn.Linear(identity_dim, cross_dim)
        self._face_mask: Optional[torch.Tensor] = None  # (H_lat, W_lat) float 0-1
        self._identity_embed: Optional[torch.Tensor] = None

    def set_identity(self, embed: torch.Tensor, face_bbox: tuple, image_size: tuple):
        """
        embed: (1, identity_dim) from InsightFace
        face_bbox: (x, y, w, h) in pixel coords
        image_size: (W, H) of generation canvas
        """
        self._identity_embed = embed
        self._face_mask = self._build_latent_face_mask(face_bbox, image_size)

    def _build_latent_face_mask(
        self,
        bbox: tuple,
        image_size: tuple,
        latent_scale: int = 8,
    ) -> torch.Tensor:
        """Build soft face mask at latent resolution for attention gating."""
        import torch.nn.functional as F

        w, h = image_size
        x, y, bw, bh = bbox
        mask = torch.zeros(1, 1, h // latent_scale, w // latent_scale)
        lx = max(0, x // latent_scale)
        ly = max(0, y // latent_scale)
        lw = max(1, bw // latent_scale)
        lh = max(1, bh // latent_scale)
        mask[:, :, ly:ly + lh, lx:lx + lw] = 1.0
        return F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1)

    def apply_to_unet(self, unet, strength: float = 0.85):
        """
        Patch U-Net cross-attention to inject identity tokens with spatial mask.
        """
        if self._identity_embed is None:
            return {}

        device = next(unet.parameters()).device
        dtype = next(unet.parameters()).dtype
        self.identity_proj = self.identity_proj.to(device=device, dtype=dtype)

        identity_tokens = self.identity_proj(
            self._identity_embed.unsqueeze(1).to(device=device, dtype=dtype)
        )

        original_processors = {}

        for name, module in unet.named_modules():
            if "attn2" not in name or not hasattr(module, "processor"):
                continue

            orig = module.processor
            original_processors[name] = orig
            face_mask = self._face_mask

            class MaskedPuLIDProcessor:
                """Wrapper around diffusers attention processor (not an nn.Module)."""

                def __init__(self, base_processor, id_tokens, mask, s):
                    self.base = base_processor
                    self.id_tokens = id_tokens
                    self.mask = mask
                    self.strength = s

                @staticmethod
                def _seq_mask(mask: torch.Tensor, seq_len: int) -> Optional[torch.Tensor]:
                    """
                    Flatten the spatial (1,1,H,W) face mask to (1, seq, 1) matching the
                    attention sequence length. Attention output is (B, seq, C) — blending
                    with an unflattened (1,1,H,W) mask broadcasts to 4D and corrupts the
                    UNet residual stream (the "got 4 and 3" crash).
                    """
                    import math

                    _, _, mh, mw = mask.shape
                    if mh * mw == 0:
                        return None
                    aspect = mw / mh
                    h = int(round(math.sqrt(seq_len / aspect)))
                    if h <= 0 or seq_len % h != 0:
                        return None
                    w = seq_len // h
                    m = torch.nn.functional.interpolate(
                        mask, size=(h, w), mode="bilinear", align_corners=False
                    )
                    return m.flatten(2).transpose(1, 2)  # (1, seq, 1)

                def __call__(self, attn, hidden_states, encoder_hidden_states=None, **kwargs):
                    out = self.base(
                        attn,
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        **kwargs,
                    )

                    if encoder_hidden_states is not None and self.id_tokens is not None:
                        id_t = self.id_tokens.to(
                            device=encoder_hidden_states.device,
                            dtype=encoder_hidden_states.dtype,
                        )
                        id_t = _expand_tokens_for_cfg(id_t, encoder_hidden_states.shape[0])
                        enc_aug = torch.cat([encoder_hidden_states, id_t], dim=1)
                        out_aug = self.base(
                            attn,
                            hidden_states,
                            encoder_hidden_states=enc_aug,
                            **kwargs,
                        )

                        blend = None
                        if self.mask is not None and out.ndim == 3:
                            m = self._seq_mask(
                                self.mask.to(device=out.device, dtype=out.dtype),
                                out.shape[1],
                            )
                            if m is not None:
                                blend = self.strength * m  # (1, seq, 1) — safe broadcast
                        if blend is None:
                            # No usable spatial mask — blend globally at half strength
                            blend = 0.5 * self.strength
                        out = out * (1 - blend) + out_aug * blend
                    return out

            # PyTorch nn.Module only accepts nn.Module children on .processor
            object.__setattr__(
                module,
                "processor",
                MaskedPuLIDProcessor(orig, identity_tokens, face_mask, strength),
            )

        return original_processors
