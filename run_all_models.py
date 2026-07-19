"""Launcher that runs the full NEW_ENGINE pipeline with every model active.

Why this wrapper exists:
- The Studio has a single shared conda env that another project pins to an
  older ``transformers``. The newer ``transformers`` required by SCHP's
  Hugging Face backend and Florence-2 is installed into ``.deps`` and put on
  ``sys.path`` here so the shared env is never modified.
- Florence-2's trusted remote code hard-imports ``flash_attn``; on hardware
  without it the model refuses to load. We neutralize only that optional import
  so Florence-2 runs with the eager attention path instead of silently falling
  back to the shape-based classifier.
"""
import os
import sys

_DEPS = os.path.join(os.path.dirname(__file__), ".deps")
if os.path.isdir(_DEPS) and _DEPS not in sys.path:
    sys.path.insert(0, _DEPS)


def _strip_flash_attn():
    """Drop flash_attn from remote-code import checks (Florence-2)."""
    from transformers.dynamic_module_utils import get_imports

    def patched_get_imports(filename):
        imports = get_imports(filename)
        return [imp for imp in imports if imp != "flash_attn"]

    import transformers.dynamic_module_utils as dmu
    dmu.get_imports = patched_get_imports


def _shim_base_image_processor():
    """Expose BaseImageProcessor at the top level for SCHP's remote code.

    ``pirocheto/schp-lip-20`` does ``from transformers import BaseImageProcessor``
    but transformers 4.41 only exports it from ``image_processing_utils``.
    """
    import transformers
    if not hasattr(transformers, "BaseImageProcessor"):
        from transformers.image_processing_utils import BaseImageProcessor
        transformers.BaseImageProcessor = BaseImageProcessor


def _alias_schp_config_class():
    """Make ``schp.configuration_schp.SCHPConfig`` identical to the HF remote class.

    The remote ``modeling_schp.py`` does ``from schp.configuration_schp import
    SCHPConfig`` and binds that object as ``config_class``. Transformers, however,
    loads the config from ``transformers_modules...configuration_schp``, producing
    a second class with the same source. ``from_pretrained`` then rejects the
    mismatch. Aliasing them before the model module is imported fixes it.
    """
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(
        "pirocheto/schp-lip-20", trust_remote_code=True
    )
    remote_cls = hf_config.__class__

    import schp.configuration_schp as local_cfg
    local_cfg.SCHPConfig = remote_cls

    # Drop any already-imported remote modeling so it re-binds config_class.
    for name in list(sys.modules):
        if "modeling_schp" in name or name.endswith("schp-lip-20"):
            # Keep the configuration module; drop modeling so it re-imports.
            if "modeling_schp" in name:
                del sys.modules[name]


def main():
    _strip_flash_attn()
    _shim_base_image_processor()
    _alias_schp_config_class()
    # Import only after sys.path + patches are ready.
    from pipeline import main as pipeline_main
    pipeline_main()


if __name__ == "__main__":
    main()
