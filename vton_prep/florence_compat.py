"""Florence-2 + transformers 5.x compatibility helpers.

Microsoft's Florence-2 remote code still assumes transformers 4.x APIs.
This module patches the cached remote files in-place (idempotent) before load.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple


# (filename, old_snippet, new_snippet)
_PATCHES: List[Tuple[str, str, str]] = [
    (
        "configuration_florence2.py",
        'if self.forced_bos_token_id is None and kwargs.get("force_bos_token_to_be_generated", False):',
        'if getattr(self, "forced_bos_token_id", None) is None and kwargs.get("force_bos_token_to_be_generated", False):',
    ),
    (
        "processing_florence2.py",
        "tokenizer.additional_special_tokens + \\",
        "list(getattr(tokenizer, 'extra_special_tokens', None) or getattr(tokenizer, 'additional_special_tokens', []) or []) + \\",
    ),
]


def _module_roots() -> List[Path]:
    return [
        Path.home() / ".cache" / "huggingface" / "modules" / "transformers_modules",
        Path.cwd() / "transformers_modules",
    ]


def _candidate_files(filename: str, model_id: str) -> List[Path]:
    paths: List[Path] = []
    try:
        from transformers.dynamic_module_utils import get_cached_module_file

        rel = Path(get_cached_module_file(model_id, filename))
        if rel.is_file():
            paths.append(rel.resolve())
    except Exception:
        pass

    for root in _module_roots():
        if root.is_dir():
            paths.extend(root.rglob(filename))

    seen = set()
    out: List[Path] = []
    for p in paths:
        key = str(p.resolve())
        if key not in seen and p.is_file():
            seen.add(key)
            out.append(p.resolve())
    return out


def _purge_florence_modules() -> None:
    drop = [
        k
        for k in list(sys.modules)
        if "florence" in k.lower() and ("transformers_modules" in k or "Florence" in k)
    ]
    for k in drop:
        del sys.modules[k]


def _patch_modeling_attn_flags(path: Path) -> bool:
    """
    Replace property-based _supports_flash_attn_2 / _supports_sdpa that break
    when language_model is not yet attached during class definition / init.
    """
    text = path.read_text(encoding="utf-8")
    marker = "def _supports_flash_attn_2(self):"
    if marker not in text:
        return False
    # Conservative: force class attrs used by from_pretrained attn selection
    old_block_start = text.find("    @property\n    def _supports_flash_attn_2(self):")
    if old_block_start < 0:
        return False
    # Find end of second property (_supports_sdpa)
    sdpa = text.find("    @property\n    def _supports_sdpa(self):", old_block_start)
    if sdpa < 0:
        return False
    # End at next blank-line + non-indent or next class-level def after return
    end = text.find("\n\n", sdpa)
    if end < 0:
        return False
    # Include through the sdpa property body
    # Find the return line of sdpa property
    ret = text.find("return self.language_model._supports_sdpa", sdpa)
    if ret < 0:
        return False
    end = text.find("\n", ret) + 1
    replacement = (
        "    _supports_flash_attn_2 = False\n"
        "    _supports_sdpa = True\n"
    )
    new_text = text[:old_block_start] + replacement + text[end:]
    if new_text == text:
        return False
    path.write_text(new_text, encoding="utf-8")
    return True


def patch_florence_remote_code(model_id: str = "microsoft/Florence-2-base") -> int:
    """
    Patch Florence-2 remote code for transformers 5.x.
    Returns number of file edits applied.
    """
    patched = 0

    for filename, old, new in _PATCHES:
        for path in _candidate_files(filename, model_id):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if old not in text:
                continue
            path.write_text(text.replace(old, new), encoding="utf-8")
            patched += 1
            print(f"[florence] Patched {filename}: {path}")

    for path in _candidate_files("modeling_florence2.py", model_id):
        try:
            if _patch_modeling_attn_flags(path):
                patched += 1
                print(f"[florence] Patched modeling attn flags: {path}")
        except OSError:
            continue

    if patched:
        _purge_florence_modules()
    return patched


def ensure_generation_config(model) -> None:
    """Fill generation token ids that transformers 5 may leave unset."""
    cfg = getattr(model, "config", None)
    gen = getattr(model, "generation_config", None)
    if cfg is None or gen is None:
        return
    text = getattr(cfg, "text_config", cfg)
    for key in (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "decoder_start_token_id",
        "forced_bos_token_id",
        "forced_eos_token_id",
    ):
        val = getattr(text, key, None)
        if val is None:
            val = getattr(cfg, key, None)
        if val is not None and getattr(gen, key, None) is None:
            setattr(gen, key, val)
