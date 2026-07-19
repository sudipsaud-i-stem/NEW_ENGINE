"""Helpers for resolving model weight paths from env settings."""

from pathlib import Path
from typing import Union


def resolve_model_file(
    path_setting: Union[str, Path, None],
    models_dir: Path,
    default_filename: str,
) -> Path:
    """
    Resolve an env model path (file or directory) to a concrete weights file.

    Checks, in order:
    1. path_setting if it points to an existing file
    2. path_setting / default_filename if path_setting is a directory
    3. any .pth file inside path_setting if it is a directory
    4. models_dir / default_filename
    """
    if path_setting:
        path = Path(path_setting)
        if path.is_file():
            return path
        if path.is_dir():
            candidate = path / default_filename
            if candidate.exists():
                return candidate
            pth_files = sorted(path.glob("*.pth"))
            if pth_files:
                return pth_files[0]

    return models_dir / default_filename
