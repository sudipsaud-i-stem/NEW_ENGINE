"""NumPy / torchvision compatibility shims for older ML dependencies."""

import sys
import types

import numpy as np

_compat_aliases = {
    "long": np.int_,
    "int": np.int_,
    "float": np.float64,
    "bool": np.bool_,
    "ulong": np.uint64,
    "uintc": np.uint32,
    "longlong": np.int64,
    "ulonglong": np.uint64,
}
for _name, _value in _compat_aliases.items():
    if not hasattr(np, _name):
        setattr(np, _name, _value)


def _install_torchvision_shim():
    """
    basicsr 1.4.2 imports torchvision.transforms.functional_tensor, removed in
    torchvision 0.17+. Without this shim Real-ESRGAN silently falls back to
    bicubic upscaling.
    """
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
        return
    except ImportError:
        pass
    try:
        from torchvision.transforms import functional as _F

        shim = types.ModuleType("torchvision.transforms.functional_tensor")
        shim.rgb_to_grayscale = _F.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = shim
    except Exception:
        pass


_install_torchvision_shim()
