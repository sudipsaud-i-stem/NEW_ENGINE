"""Bridge to NEW_ENGINE stages 1–3 (person / garment / smart mask).

Runs in a subprocess so glamtech's pinned transformers env is never touched.
Produces an IDM-VTON inpaint mask (white = editable) plus analysis metadata.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

# Monorepo: NEW_ENGINE/server/app/stages/ → parents[3] is NEW_ENGINE root.
# Legacy sibling: glamtech-vton next to NEW_ENGINE under the studio root.
_HERE = Path(__file__).resolve()
_CANDIDATES = [
    _HERE.parents[3],
    _HERE.parents[3] / "NEW_ENGINE",
    _HERE.parents[4] / "NEW_ENGINE",
]
NEW_ENGINE_DIR = next(
    (p for p in _CANDIDATES if (p / "run_all_models.py").is_file()),
    _HERE.parents[3],
)
RUNNER = NEW_ENGINE_DIR / "run_all_models.py"

CATEGORY_MAP = {
    "jacket": "upper_body",
    "coat": "upper_body",
    "hoodie": "upper_body",
    "sweater": "upper_body",
    "shirt": "upper_body",
    "tshirt": "upper_body",
    "top": "upper_body",
    "blouse": "upper_body",
    "dress": "dresses",
    "jumpsuit": "dresses",
    "pants": "lower_body",
    "trousers": "lower_body",
    "jeans": "lower_body",
    "shorts": "lower_body",
    "skirt": "lower_body",
    "saree": "saree",
    "lehenga": "lehenga",
}


def map_new_engine_category(ne_category: str, fallback: str = "upper_body") -> str:
    return CATEGORY_MAP.get((ne_category or "").lower().strip(), fallback or "upper_body")


def _copy_if_exists(src: Path, dest: Path) -> Optional[str]:
    if not src.exists():
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return str(dest.resolve())


def run_new_engine(
    person_path: str,
    garment_path: str,
    output_dir: Path,
    device: str = "cuda",
    timeout_s: int = 360,
) -> Dict[str, Any]:
    """Run NEW_ENGINE stages 1–3 and collect mask + analysis artifacts."""
    if not RUNNER.exists():
        raise FileNotFoundError(f"NEW_ENGINE runner not found: {RUNNER}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "new_engine_run.log"

    cmd = [
        sys.executable,
        str(RUNNER),
        "-p",
        str(Path(person_path).resolve()),
        "-g",
        str(Path(garment_path).resolve()),
        "-o",
        str(output_dir),
        "--device",
        device,
    ]
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(NEW_ENGINE_DIR),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    elapsed_ms = (time.time() - t0) * 1000
    log_path.write_text(
        (proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""),
        encoding="utf-8",
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(f"NEW_ENGINE failed (exit {proc.returncode}): {tail}")

    return collect_new_engine_outputs(output_dir, elapsed_ms=elapsed_ms)


def collect_new_engine_outputs(
    output_dir: Path, elapsed_ms: float = 0.0
) -> Dict[str, Any]:
    """Load masks / stats from a finished NEW_ENGINE run directory."""
    output_dir = Path(output_dir)
    stage1 = output_dir / "stage1_person"
    stage2 = output_dir / "stage2_garment"
    stage3 = output_dir / "stage3_mask"

    mask_npy = stage3 / "final_mask.npy"
    mask_png = stage3 / "04_final_mask.png"
    if mask_npy.exists():
        arr = np.load(str(mask_npy))
        final_mask = Image.fromarray(arr.astype(np.uint8), mode="L")
    elif mask_png.exists():
        final_mask = Image.open(mask_png).convert("L")
    else:
        raise FileNotFoundError(f"NEW_ENGINE final mask missing under {stage3}")

    # Binary polarity: white (255) = editable for IDM-VTON.
    arr = np.array(final_mask)
    final_mask = Image.fromarray(((arr > 127) * 255).astype(np.uint8), mode="L")

    attrs: Dict[str, Any] = {}
    attrs_json = stage2 / "attributes.json"
    if attrs_json.exists():
        try:
            attrs = json.loads(attrs_json.read_text(encoding="utf-8"))
        except Exception:
            attrs = {}

    # Fallback: parse from garment viz caption file if present.
    if not attrs:
        for name in ("02_attributes.png", "attributes.txt"):
            p = stage2 / name
            if p.suffix == ".txt" and p.exists():
                attrs["raw"] = p.read_text(encoding="utf-8")[:500]

    h, w = np.array(final_mask).shape
    editable_px = int(np.count_nonzero(np.array(final_mask) > 127))
    total = max(1, h * w)
    editable_pct = round(100.0 * editable_px / total, 2)

    protected_path = stage3 / "01_protected_mask.png"
    protected_pct = None
    if protected_path.exists():
        prot = np.array(Image.open(protected_path).convert("L"))
        protected_pct = round(100.0 * int(np.count_nonzero(prot > 127)) / total, 2)

    artifacts = {
        "person_parsing": stage1 / "01_parsing.png",
        "person_pose": stage1 / "02_pose.png",
        "person_face": stage1 / "03_face.png",
        "person_hair": stage1 / "04_hair.png",
        "person_hands": stage1 / "05_hands.png",
        "garment_segmentation": stage2 / "01_segmentation.png",
        "garment_rgba": stage2 / "03_garment_rgba.png",
        "protected_mask": stage3 / "01_protected_mask.png",
        "editable_mask": stage3 / "02_editable_mask.png",
        "composite_mask": stage3 / "03_composite_mask.png",
        "final_mask": stage3 / "04_final_mask.png",
        "tight_hand_mask": stage3 / "06_tight_hand_mask.png",
        "distal_arm_protect": stage3 / "07_distal_arm_protect.png",
        "mask_visualization": stage3 / "mask_visualization.png",
    }
    paths = {k: str(v.resolve()) for k, v in artifacts.items() if v.exists()}

    # Atomic hand hull for post-paste-back + post-dilate carve-out.
    tight_hand_mask: Optional[Image.Image] = None
    tight_npy = stage3 / "tight_hand_mask.npy"
    tight_png = stage3 / "06_tight_hand_mask.png"
    if tight_npy.exists():
        tarr = np.load(str(tight_npy))
        tight_hand_mask = Image.fromarray(
            ((tarr > 127) * 255).astype(np.uint8), mode="L"
        )
    elif tight_png.exists():
        tarr = np.array(Image.open(tight_png).convert("L"))
        tight_hand_mask = Image.fromarray(
            ((tarr > 127) * 255).astype(np.uint8), mode="L"
        )

    distal_arm_protect: Optional[Image.Image] = None
    distal_npy = stage3 / "distal_arm_protect.npy"
    distal_png = stage3 / "07_distal_arm_protect.png"
    if distal_npy.exists():
        darr = np.load(str(distal_npy))
        distal_arm_protect = Image.fromarray(
            ((darr > 127) * 255).astype(np.uint8), mode="L"
        )
    elif distal_png.exists():
        darr = np.array(Image.open(distal_png).convert("L"))
        distal_arm_protect = Image.fromarray(
            ((darr > 127) * 255).astype(np.uint8), mode="L"
        )

    # Mirror NEW_ENGINE mask_generator priors for analysis display + prompts.
    cat = (attrs.get("category") or attrs.get("garment_category") or "unknown").lower()
    sleeve = (attrs.get("sleeve") or "unknown").lower()
    if sleeve in {"", "unknown", "none"} and cat in {"jacket", "coat", "hoodie", "sweater"}:
        sleeve = "full"
    # Trust NEW_ENGINE garment neck — do NOT force jackets → high collar.
    neck = (attrs.get("neck") or "unknown").lower()
    if neck in {"", "unknown", "none"}:
        neck = "round"
    length = (attrs.get("length") or "unknown").lower()
    if cat in {"jacket", "coat", "hoodie"} and length in {
        "", "unknown", "none", "crop", "waist"
    }:
        length = "hip"
    # Persist normalized attrs so Stage-2 UI / IDM prompts show garment truth.
    attrs = dict(attrs)
    attrs["category"] = cat
    attrs["sleeve"] = sleeve
    attrs["neck"] = neck
    attrs["length"] = length

    analysis = {
        "engine": "NEW_ENGINE",
        "stages": "1-3",
        "mask_shape": [int(w), int(h)],
        "editable_pct": editable_pct,
        "protected_pct": protected_pct,
        "garment_category": cat,
        "sleeve": sleeve,
        "neck": neck,
        "length": length,
        "attributes": attrs,
        "duration_ms": round(elapsed_ms, 1),
        "notes": [
            "White pixels in final_mask = IDM-VTON editable region",
            "Black pixels = protected (face/hands/etc.)",
            "Sleeve/neck rules follow garment attributes, not person clothing",
        ],
    }

    return {
        "output_dir": str(output_dir.resolve()),
        "final_mask": final_mask,
        "tight_hand_mask": tight_hand_mask,
        "distal_arm_protect": distal_arm_protect,
        "paths": paths,
        "attributes": attrs,
        "analysis": analysis,
        "elapsed_ms": elapsed_ms,
    }


def publish_artifacts_to_job(
    ne_result: Dict[str, Any], job_stage_dir: Path
) -> Dict[str, str]:
    """Copy NEW_ENGINE viz into glamtech job outputs for the /test1 UI."""
    dest_root = Path(job_stage_dir) / "new_engine"
    dest_root.mkdir(parents=True, exist_ok=True)
    published: Dict[str, str] = {}
    for key, src in (ne_result.get("paths") or {}).items():
        dest = dest_root / Path(src).name
        # Prefer stable names keyed by role
        dest = dest_root / f"{key}{Path(src).suffix}"
        copied = _copy_if_exists(Path(src), dest)
        if copied:
            published[key] = copied
    # Also dump analysis JSON
    analysis_path = dest_root / "analysis.json"
    analysis_path.write_text(
        json.dumps(ne_result.get("analysis") or {}, indent=2), encoding="utf-8"
    )
    published["analysis_json"] = str(analysis_path.resolve())
    return published


def _remap_binary_mask(
    mask: Image.Image,
    width: int,
    height: int,
    original_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    import cv2

    arr = ((np.array(mask.convert("L")) > 127) * 255).astype(np.uint8)
    if original_size is not None:
        ow, oh = int(original_size[0]), int(original_size[1])
        if ow > 0 and oh > 0:
            arr = cv2.resize(arr, (ow, oh), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(arr, (width, height), interpolation=cv2.INTER_NEAREST)


def mask_to_vton_size(
    mask: Image.Image,
    width: int,
    height: int,
    original_size: Optional[Tuple[int, int]] = None,
    dilate_px: int = 11,
    protect_mask: Optional[Image.Image] = None,
) -> Tuple[Image.Image, Image.Image]:
    """Map NEW_ENGINE mask onto IDM canvas via original resolution.

    NE uses 512×768 stretch; glamtech uses 768×1024 stretch. Going
    NE → original → VTON keeps person geometry aligned, then a light dilate
    closes shoulder/collar holes so pixels aren't left unmapped.

    ``protect_mask`` (atomic hands plus sleeve-specific distal arms) is carved
    out AFTER dilation so short/half-sleeve geometry survives the bridge.
    """
    import cv2

    arr = _remap_binary_mask(mask, width, height, original_size=original_size)
    if dilate_px and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px | 1, dilate_px | 1))
        arr = cv2.dilate(arr, k, iterations=1)
        arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, k, iterations=1)
    if protect_mask is not None:
        protect = _remap_binary_mask(
            protect_mask, width, height, original_size=original_size
        )
        arr = cv2.bitwise_and(arr, cv2.bitwise_not(protect))
    inpaint = Image.fromarray(arr, mode="L")
    gray = np.where(arr > 127, 127, 0).astype(np.uint8)
    mask_gray = Image.fromarray(gray, mode="L")
    return inpaint, mask_gray


def apply_mask_to_preprocessing(
    preprocessing,
    inpaint: Image.Image,
    mask_gray: Image.Image,
    union_with_existing: bool = True,
    protect_mask: Optional[Image.Image] = None,
    original_size: Optional[Tuple[int, int]] = None,
):
    """Override glamtech Stage-3 inpaint with NEW_ENGINE smart mask.

    NEW_ENGINE remains authoritative for geometry. ``union_with_existing`` is
    retained for the non-hybrid compatibility path, but hybrid callers should
    disable it because the existing mask contains full arm corridors.
    """
    import cv2

    ne = ((np.array(inpaint.convert("L")) > 127) * 255).astype(np.uint8)
    if union_with_existing and getattr(preprocessing, "inpaint_mask", None) is not None:
        old = ((np.array(preprocessing.inpaint_mask.convert("L")) > 127) * 255).astype(np.uint8)
        # Keep NE as authority on arms; fill NE holes from glamtech torso-ish region
        # by taking union then preferring NE distal carve is already in NE mask.
        merged = cv2.bitwise_or(ne, old)
        # If NE is much smaller than glamtech, prefer union (coverage); else NE.
        ne_frac = float(ne.mean()) / 255.0
        old_frac = float(old.mean()) / 255.0
        if ne_frac < old_frac * 0.55:
            ne = merged
        else:
            # Still fill small holes inside NE bbox from glamtech.
            ne = cv2.bitwise_or(ne, cv2.bitwise_and(old, cv2.dilate(ne, np.ones((15, 15), np.uint8))))
    if protect_mask is not None:
        h, w = ne.shape[:2]
        protect = _remap_binary_mask(
            protect_mask, w, h, original_size=original_size
        )
        ne = cv2.bitwise_and(ne, cv2.bitwise_not(protect))
    inpaint = Image.fromarray(ne, mode="L")
    mask_gray = Image.fromarray(np.where(ne > 127, 127, 0).astype(np.uint8), mode="L")
    preprocessing.inpaint_mask = inpaint
    preprocessing.mask_gray = mask_gray
    if getattr(preprocessing, "debug_images", None) is not None:
        preprocessing.debug_images["inpaint_mask"] = inpaint.convert("RGB")
        preprocessing.debug_images["mask_gray"] = mask_gray.convert("RGB")
        preprocessing.debug_images["new_engine_inpaint"] = inpaint.convert("RGB")
    return preprocessing
