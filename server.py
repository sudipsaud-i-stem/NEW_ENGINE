"""Flask backend for the person-first VTON prep debug viewer."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
SAMPLES = ROOT / "samples"
UPLOADS = ROOT / "uploads"
WEB = ROOT / "web"

OUTPUTS.mkdir(exist_ok=True)
SAMPLES.mkdir(exist_ok=True)
UPLOADS.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(WEB), static_url_path="")
CORS(app)

# Lazy-loaded warm GPU pipeline singleton
_vton_pipeline = None
_pipeline_lock = threading.Lock()
_job_status: Dict[str, Any] = {"running": False, "message": "", "last_run": None}


def _detect_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"[gpu] {name} ({vram:.1f} GB)")
            return "cuda"
    except Exception as exc:
        print(f"[gpu] detect failed: {exc}")
    print("[gpu] CUDA not available — using CPU")
    return "cpu"


def get_vton_pipeline(
    category: str = "tops",
    enable_florence: bool = True,
    enable_sam2: bool = True,
    enable_occluders: bool = False,
):
    """Reuse one warm pipeline so Florence+SAM2 stay in VRAM across runs."""
    global _vton_pipeline

    # 6GB-safe: occluders use load→detect→unload (not kept warm with Florence)
    # Still default OFF in UI; allow when user enables them.
    if enable_occluders:
        print("[pipeline] Occluders ON (sequential: load DINO → detect → unload before Florence)")

    with _pipeline_lock:
        from vton_prep import VtonPrepConfig, VtonPrepPipeline

        need_new = _vton_pipeline is None
        if not need_new:
            cfg = _vton_pipeline.config
            if (
                cfg.enable_florence != enable_florence
                or cfg.enable_sam2 != enable_sam2
                or cfg.enable_occluders != enable_occluders
            ):
                need_new = True

        if need_new:
            device = _detect_device()
            print(
                f"[pipeline] Building warm VTON stack on {device} "
                f"(florence={enable_florence}, sam2={enable_sam2}, occluders={enable_occluders})"
            )
            _vton_pipeline = VtonPrepPipeline(
                VtonPrepConfig(
                    category=category,
                    device=device,
                    enable_florence=enable_florence,
                    enable_sam2=enable_sam2,
                    enable_occluders=enable_occluders,
                    keep_models_loaded=True,
                    preload_editors=True,
                    keep_person_extractor=False,
                    add_only=True,
                    save_debug=True,
                )
            )
        else:
            _vton_pipeline.config.category = category
        return _vton_pipeline


STAGE_MANIFEST = [
    {
        "id": "person",
        "title": "0. Person Extract",
        "description": "BiRefNet/SAM2 person isolation + soft alpha matte (person-first).",
        "files": [
            "00_person_isolated.jpg",
            "00_person_mask.png",
            "00_alpha_matte.png",
            "00_alpha_matte_prepared.png",
        ],
    },
    {
        "id": "input",
        "title": "1. Input + Prep",
        "description": "Original image and CLAHE / denoise / sharpen on isolated person.",
        "files": ["input.jpg", "input.png", "01_prepared.jpg"],
    },
    {
        "id": "occluders",
        "title": "2. Occluders",
        "description": "Grounding DINO protect regions (constrained to person).",
        "files": ["02_occluders.png", "02_occluders_overlay.jpg"],
    },
    {
        "id": "segformer",
        "title": "3. SegFormer Garment Mask",
        "description": "FASHN parse on white-bg person; labels forced outside person_mask=0.",
        "files": [
            "03_semantic_map.png",
            "semantic_map.png",
            "03_garment_raw.png",
            "03_preserve.png",
            "03_edit_mask_raw.png",
            "03_edit_mask_raw_overlay.jpg",
            "mask_initial.png",
            "initial_overlay.jpg",
        ],
    },
    {
        "id": "leakage",
        "title": "4a. Leakage + Florence Targets",
        "description": "Leakage heatmap and Florence-2 targets (person-bounded).",
        "files": [
            "04_leakage_heatmap.jpg",
            "04_leakage_raw.png",
            "04_hole_regions.png",
            "04_florence_targets_overlay.jpg",
            "leakage_heatmap.jpg",
            "leakage_raw.png",
            "error_regions.png",
        ],
    },
    {
        "id": "refined",
        "title": "4b. SAM2 / Editor Output",
        "description": "Refined garment mask after Florence→SAM2 (add-only) execution.",
        "files": [
            "05_edit_mask_refined.png",
            "05_edit_mask_refined_overlay.jpg",
            "mask_refined.png",
            "refined_overlay.jpg",
        ],
    },
    {
        "id": "agnostic",
        "title": "5. Agnostic + Neck Bridge",
        "description": "VTON agnostic silhouette bounded by person_mask + neck bridge.",
        "files": ["06_agnostic_mask.png", "06_agnostic_overlay.jpg"],
    },
    {
        "id": "composite",
        "title": "7. Composite-Back Demo",
        "description": "Isolated person blended onto original background via Stage-0 alpha.",
        "files": ["07_composite_demo.jpg"],
    },
    {
        "id": "debug",
        "title": "6. Debug Panel",
        "description": "Prepared | raw | refined | agnostic comparison.",
        "files": ["debug_panel.jpg", "debug_pose.jpg"],
    },
]


def parse_metrics(path: Path) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if not path.exists():
        return metrics
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if val.lower() in {"true", "false"}:
            metrics[key] = val.lower() == "true"
        else:
            try:
                metrics[key] = float(val) if "." in val else int(val)
            except ValueError:
                metrics[key] = val
    return metrics


def list_class_masks(run_dir: Path) -> List[Dict[str, str]]:
    class_dir = run_dir / "classes"
    if not class_dir.exists():
        return []
    items = []
    for p in sorted(class_dir.glob("*.png")):
        items.append(
            {
                "name": p.stem,
                "url": f"/files/{run_dir.name}/classes/{p.name}",
            }
        )
    return items


def resolve_existing(run_dir: Path, candidates: List[str]) -> List[Dict[str, str]]:
    found = []
    for name in candidates:
        p = run_dir / name
        if p.exists():
            found.append({"name": name, "url": f"/files/{run_dir.name}/{name}"})
    return found


def build_run_payload(name: str) -> Optional[Dict[str, Any]]:
    run_dir = OUTPUTS / name
    if not run_dir.is_dir():
        return None

    # Prefer saved input; else fall back to samples/<name>.*
    input_url = None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = run_dir / f"input{ext}"
        if candidate.exists():
            input_url = f"/files/{name}/{candidate.name}"
            break
    if input_url is None:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            sample = SAMPLES / f"{name}{ext}"
            if sample.exists():
                input_url = f"/samples/{sample.name}"
                break

    stages = []
    for stage in STAGE_MANIFEST:
        files = resolve_existing(run_dir, stage["files"])
        if stage["id"] == "input" and input_url:
            files = [{"name": "input", "url": input_url}] + files
        stages.append(
            {
                **stage,
                "files": files,
                "available": len(files) > 0,
            }
        )

    metrics = parse_metrics(run_dir / "metrics.txt")
    classes = list_class_masks(run_dir)

    # Accuracy-oriented derived metrics
    initial = metrics.get("initial_leakage_score")
    final = metrics.get("final_leakage_score")
    delta = None
    if isinstance(initial, (int, float)) and isinstance(final, (int, float)):
        delta = float(initial) - float(final)

    return {
        "name": name,
        "metrics": metrics,
        "derived": {
            "leakage_delta": delta,
            "improved": metrics.get("improved"),
            "class_count": len(classes),
        },
        "stages": stages,
        "classes": classes,
        "debug_panel": f"/files/{name}/debug_panel.jpg"
        if (run_dir / "debug_panel.jpg").exists()
        else None,
    }


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/api/health")
def health():
    gpu = {"cuda": False}
    try:
        import torch

        gpu["cuda"] = bool(torch.cuda.is_available())
        if gpu["cuda"]:
            gpu["name"] = torch.cuda.get_device_name(0)
            gpu["vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            )
            gpu["allocated_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
    except Exception as exc:
        gpu["error"] = str(exc)
    return jsonify({"ok": True, "job": _job_status, "gpu": gpu, "warm_pipeline": _vton_pipeline is not None})


@app.get("/api/runs")
def api_runs():
    runs = []
    if OUTPUTS.exists():
        for d in sorted(OUTPUTS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir():
                metrics = parse_metrics(d / "metrics.txt")
                runs.append(
                    {
                        "name": d.name,
                        "mtime": d.stat().st_mtime,
                        "metrics": metrics,
                        "has_debug": (d / "debug_panel.jpg").exists(),
                    }
                )
    return jsonify({"runs": runs, "job": _job_status})


@app.get("/api/runs/<name>")
def api_run(name: str):
    payload = build_run_payload(secure_filename(name) or name)
    if payload is None:
        # allow folder names with underscores etc. without over-sanitizing
        payload = build_run_payload(name)
    if payload is None:
        return jsonify({"error": "Run not found"}), 404
    return jsonify(payload)


@app.get("/files/<path:subpath>")
def serve_output(subpath: str):
    return send_from_directory(OUTPUTS, subpath)


@app.get("/samples/<path:subpath>")
def serve_sample(subpath: str):
    return send_from_directory(SAMPLES, subpath)


@app.post("/api/run")
def api_run_pipeline():
    if _job_status["running"]:
        return jsonify({"error": "A job is already running", "job": _job_status}), 409

    # Defaults: GPU warm path ON (disable_* unchecked in UI)
    disable_sam2 = request.form.get("disable_sam2", "false").lower() == "true"
    disable_florence = request.form.get("disable_florence", "false").lower() == "true"
    # Prefer explicit enable flag; fall back to legacy disable_occluders
    if "enable_occluders" in request.form:
        enable_occluders = request.form.get("enable_occluders", "false").lower() == "true"
    else:
        enable_occluders = request.form.get("disable_occluders", "true").lower() == "false"
    category = request.form.get("category", "tops")
    file = request.files.get("image")
    sample_name = request.form.get("sample")

    if file and file.filename:
        filename = secure_filename(file.filename)
        stem = Path(filename).stem
        dest = UPLOADS / filename
        file.save(dest)
        image_path = dest
    elif sample_name:
        sample_name = secure_filename(sample_name)
        image_path = SAMPLES / sample_name
        if not image_path.exists():
            return jsonify({"error": f"Sample not found: {sample_name}"}), 404
        stem = image_path.stem
    else:
        return jsonify({"error": "Provide image upload or sample name"}), 400

    def worker():
        _job_status.update(
            {
                "running": True,
                "message": f"Processing {image_path.name}...",
                "last_run": None,
            }
        )
        try:
            _job_status["message"] = (
                f"Warm VTON on GPU ({category}): "
                f"florence={'on' if not disable_florence else 'off'}, "
                f"sam2={'on' if not disable_sam2 else 'off'}, "
                f"occluders={'on' if enable_occluders else 'off'}..."
            )
            pipe = get_vton_pipeline(
                category=category,
                enable_florence=not disable_florence,
                enable_sam2=not disable_sam2,
                enable_occluders=enable_occluders,
            )
            _job_status["message"] = f"Running inference on {image_path.name}..."
            result = pipe.run(image_path, output_dir=OUTPUTS, category=category)
            metrics = {
                "initial": result.stage4.initial_leakage.score,
                "final": result.stage4.final_leakage.score,
                "improved": result.stage4.improved,
                "category": result.category,
                "occluders": len(result.occluder_detections),
                "neck_continuity": result.stage4.neck_metrics.get("neck_continuity"),
                "editor_backend": result.stage4.editor_backend,
                "person_backend": result.person_backend,
                "device": pipe.config.device,
            }

            _job_status.update(
                {
                    "running": False,
                    "message": "Done",
                    "last_run": stem,
                    "metrics": metrics,
                }
            )
        except Exception as exc:
            import traceback

            _job_status.update(
                {
                    "running": False,
                    "message": f"Error: {exc}",
                    "last_run": None,
                    "traceback": traceback.format_exc(),
                }
            )

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"ok": True, "job": _job_status, "stem": stem})


@app.post("/api/cancel")
def api_cancel():
    """Soft-cancel flag — marks job idle so UI unlocks (in-flight work may finish)."""
    _job_status.update(
        {
            "running": False,
            "message": "Cancelled / reset",
            "last_run": _job_status.get("last_run"),
        }
    )
    return jsonify({"ok": True, "job": _job_status})


@app.get("/api/samples")
def api_samples():
    items = []
    for p in sorted(SAMPLES.glob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            items.append({"name": p.name, "url": f"/samples/{p.name}"})
    return jsonify({"samples": items})


def main():
    print("VTON Prep Debug Viewer -> http://127.0.0.1:7860")
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)


if __name__ == "__main__":
    main()
