"""
VTON Pipeline Orchestrator
==========================
Stage flow:
  1. Input Validation
  2. Light enhance (skip if person already >=768px)
  3. Preprocess (DWPose + LIP parse + DensePose)
  4. IDM-VTON garment transfer
  5. Safe composite: restore original background + face/hair/lower body
  6. Lanczos resize to original size
  7. Quality check

Aggressive body re-composites / tone / ESRGAN finals are intentionally off —
they caused dark halos and HDR crunch (job 72c59688).
"""

import app.utils.numpy_compat  # noqa: F401

import gc
import os
import time
import traceback
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
from PIL import Image

from app.config import settings, VTON_WIDTH, VTON_HEIGHT

from app.stages.stage1_validation import InputValidator
from app.stages.stage2_upscaling import ImageUpscaler
from app.stages.stage3_preprocessing import PreprocessingProcessor
from app.stages.stage4_idm_vton import IDMVTONProcessor
from app.stages.stage5_face_restore import FaceRestorer
from app.stages.stage5_parsing_composite import ParsingCompositor
from app.stages.stage5b_skin_correction import SkinToneCorrector
from app.stages.stage6_super_resolution import SuperResolutionProcessor
from app.stages.stage6_quality_check import QualityChecker
from app.utils.preprocess_viz import overlay_pose_on_person
from app.utils.image_analysis import analyze_image
from app.utils.job_logger import get_job_logger
from app.services.job_store import update_job


class VTONPipeline:
    """
    Production VTON Pipeline — optimized for Indian/Nepali markets.
    Core engine: IDM-VTON (UNet architecture unchanged).
    """

    def __init__(
        self,
        enable_face_restore: bool = True,
        enable_quality_check: bool = True,
    ):
        self.enable_face_restore = enable_face_restore
        self.enable_quality_check = enable_quality_check

        print("[VTON] initializing pipeline...", flush=True)

        # Load IDM-VTON first while GPU/RAM are free.
        self.idm_vton = IDMVTONProcessor()
        print("[VTON] loading IDM-VTON weights (~27 GB)...", flush=True)
        try:
            self.idm_vton.wrapper.load()
            print("[VTON] IDM-VTON ready", flush=True)
        except Exception as e:
            print(f"[VTON] IDM-VTON preload failed: {e}", flush=True)

        self.validator = InputValidator()
        self.upscaler = ImageUpscaler()
        self.preprocessor = PreprocessingProcessor()
        self.idm_vton.set_pulid_encoder(self.preprocessor.pulid_encoder)
        self.face_restorer = FaceRestorer() if enable_face_restore else None
        self.parsing_compositor = ParsingCompositor()
        self.skin_corrector = SkinToneCorrector()
        self.super_resolution = SuperResolutionProcessor()
        self.quality_checker = QualityChecker() if enable_quality_check else None

        print("[VTON] pipeline initialized", flush=True)

    @staticmethod
    def _clear_vram():
        """L4 24GB: aggressively reclaim VRAM between heavy stages."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    @staticmethod
    def _isolate_garment(garment: Image.Image) -> Image.Image:
        """
        Remove flat-lay background with rembg, composite onto neutral gray (128).
        White backgrounds pollute CLIP/IP-Adapter and wash out garment color.
        Falls back to BiRefNet, which handles white garment on white background
        where rembg is unavailable or fails.
        """
        if not settings.ENABLE_GARMENT_BG_REMOVAL:
            return garment
        try:
            from rembg import remove
        except ImportError:
            return VTONPipeline._isolate_garment_birefnet(garment)
        try:
            cutout = remove(garment)  # RGBA
            # Neutral 50% gray — preserves color/texture better than white
            gray_bg = Image.new("RGB", cutout.size, (128, 128, 128))
            gray_bg.paste(cutout, mask=cutout.split()[-1])
            # Mild contrast lift so suede/grain survives CLIP embedding
            arr = np.array(gray_bg, dtype=np.float32)
            mean = arr.mean(axis=(0, 1), keepdims=True)
            arr = np.clip((arr - mean) * 1.08 + mean, 0, 255)
            return Image.fromarray(arr.astype(np.uint8))
        except Exception as e:
            print(f"   ⚠️ rembg failed ({e}) — switching to BiRefNet", flush=True)
            return VTONPipeline._isolate_garment_birefnet(garment)

    _birefnet_model = None

    @staticmethod
    def _isolate_garment_birefnet(garment: Image.Image) -> Image.Image:
        """BiRefNet background removal for the garment reference image."""
        try:
            import torch

            if VTONPipeline._birefnet_model is None:
                from transformers import AutoModelForImageSegmentation

                print("   📥 Loading BiRefNet for garment isolation...", flush=True)
                model = AutoModelForImageSegmentation.from_pretrained(
                    "ZhengPeng7/BiRefNet", trust_remote_code=True
                )
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model.to(device).eval()
                VTONPipeline._birefnet_model = (model, device)

            model, device = VTONPipeline._birefnet_model
            rgb = garment.convert("RGB")
            w, h = rgb.size
            arr = np.array(rgb.resize((1024, 1024), Image.LANCZOS), dtype=np.float32)
            arr = arr / 255.0
            arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array(
                [0.229, 0.224, 0.225]
            )
            tensor = (
                torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().to(device)
            )
            with torch.inference_mode():
                out = model(tensor)
            pred = out.logits if hasattr(out, "logits") else out
            while isinstance(pred, (tuple, list)):
                pred = pred[-1]
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            alpha = torch.sigmoid(pred)[0, 0].float().cpu().numpy()
            alpha_img = Image.fromarray(
                (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
            ).resize((w, h), Image.BILINEAR)

            neutral = Image.new("RGB", (w, h), (128, 128, 128))
            neutral.paste(rgb, mask=alpha_img)
            return neutral
        except Exception as e:
            print(f"   ⚠️ BiRefNet isolation failed ({e}) — using original", flush=True)
            return garment

    def _prepare_garment(self, garment: Image.Image, target_w: int, target_h: int) -> Image.Image:
        """Tight-crop then letterbox so the product fills ~92% of the VTON frame.

        A small floating garment on a huge gray canvas makes IDM paint a
        tiny try-on. Crop empty padding first, then scale up with a thin margin.
        """
        arr = np.array(garment.convert("RGB"))
        # Non-neutral pixels = garment (gray 128 canvas / white studio bg).
        diff = np.abs(arr.astype(np.int16) - 128).max(axis=2)
        content = diff > 12
        if not content.any():
            gray = arr.mean(axis=2)
            content = (gray < 245) & (gray > 10)
        if content.any():
            ys, xs = np.where(content)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            pad = max(4, int(0.02 * max(y1 - y0, x1 - x0)))
            y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
            y1, x1 = min(arr.shape[0], y1 + pad), min(arr.shape[1], x1 + pad)
            garment = Image.fromarray(arr[y0:y1, x0:x1])

        gw, gh = garment.size
        # Fill most of the frame (small margin) — never crop the product.
        margin = 0.04
        scale = min(
            (target_w * (1.0 - margin)) / max(gw, 1),
            (target_h * (1.0 - margin)) / max(gh, 1),
        )
        nw = max(1, int(round(gw * scale)))
        nh = max(1, int(round(gh * scale)))
        resized = garment.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (128, 128, 128))
        left = (target_w - nw) // 2
        top = (target_h - nh) // 2
        canvas.paste(resized, (left, top))
        return canvas

    def _save_debug_images(self, stage_dir: Path, debug: dict, person_vton: Image.Image) -> dict:
        saved = {}
        if debug.get("dwpose_skeleton") and person_vton:
            debug["dwpose_overlay"] = overlay_pose_on_person(
                person_vton, debug["dwpose_skeleton"]
            )
        elif debug.get("openpose_skeleton") and person_vton:
            debug["dwpose_overlay"] = overlay_pose_on_person(
                person_vton, debug["openpose_skeleton"]
            )
        for name, img in debug.items():
            if img is not None:
                path = self._save_stage_image(img, stage_dir, f"preprocess_{name}.png")
                saved[name] = path
        return saved

    def _stage_dir(self, job_id: str) -> Path:
        stage_dir = settings.OUTPUTS_DIR / job_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        return stage_dir

    def _save_stage_image(self, image: Image.Image, stage_dir: Path, filename: str) -> str:
        path = Path(stage_dir).resolve() / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return str(path)

    def _record_stage(
        self,
        stages: list,
        stage_num,  # int or float (e.g. 5.1)
        name: str,
        status: str,
        analysis: str,
        duration_ms: float,
        image_path: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        job_id: Optional[str] = None,
    ):
        stages.append({
            "stage": stage_num,
            "name": name,
            "status": status,
            "analysis": analysis,
            "duration_ms": round(duration_ms, 1),
            "output_image": image_path,
            "details": extra or {},
        })
        if job_id:
            update_job(job_id, stages=list(stages))

    def run(
        self,
        person_path: str,
        garment_path: str,
        category: str = "upper_body",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = 42,
        enable_upscale: bool = False,
        enable_face_restore: bool = True,
        output_format: str = "png",
        job_id: str = None,
        garment_description: str = "",
    ) -> Dict[str, Any]:
        job_id = job_id or str(int(time.time()))
        jlog = get_job_logger(job_id)
        output_dir = settings.OUTPUTS_DIR.resolve()
        stage_dir = self._stage_dir(job_id)
        os.makedirs(output_dir, exist_ok=True)

        def _progress(msg: str):
            update_job(job_id, status="running", progress=msg)

        stages: list = []
        result = {
            "success": False,
            "result_path": None,
            "quality_score": None,
            "multiview_paths": None,
            "quality_details": {},
            "stages": stages,
            "job_id": job_id,
            "log_path": str(jlog.log_path),
            "error": None,
        }

        try:
            jlog.header("South-Asia VTON Pipeline")
            jlog.info(
                f"category={category} steps={num_inference_steps} "
                f"guidance={guidance_scale} seed={seed}"
            )
            print(f"[VTON] job={job_id} start category={category} steps={num_inference_steps}")
            update_job(job_id, status="running", progress="Starting")

            person_img = Image.open(person_path).convert("RGB")
            garment_img = Image.open(garment_path).convert("RGB")
            original_person = person_img.copy()
            original_size = person_img.size  # exact W,H restored at the end
            garment_flat = garment_img.copy()

            # ── STAGE 1: Input Validation ──
            _progress("Stage 1/7: Validating images")
            jlog.stage_start(1, "Input Validation")
            t0 = time.time()
            print(f"[VTON] job={job_id} stage=1 validation")
            self.validator.validate(person_img, garment_img, category)
            person_preview = self._save_stage_image(person_img, stage_dir, "stage_1_person_input.png")
            garment_preview = self._save_stage_image(garment_img, stage_dir, "stage_1_garment_input.png")
            self._record_stage(
                stages, 1, "Input Validation", "success",
                f"Person {person_img.size[0]}x{person_img.size[1]}, "
                f"garment {garment_img.size[0]}x{garment_img.size[1]}, category={category}",
                (time.time() - t0) * 1000,
                person_preview,
                {"garment_image": garment_preview, "category": category},
                job_id=job_id,
            )
            jlog.stage_ok(
                1, "Input Validation",
                f"person={person_img.size} garment={garment_img.size}",
                (time.time() - t0) * 1000,
            )

            # ── STAGE 2: Image Enhancement (optional; skip person Real-ESRGAN to keep skin clean) ──
            _progress("Stage 2/7: Enhancing images")
            jlog.stage_start(2, "Image Enhancement")
            t0 = time.time()
            print(f"[VTON] job={job_id} stage=2 enhance upscale={enable_upscale}")
            person_before = person_img.size
            garment_before = garment_img.size
            if enable_upscale:
                # Hard guard: never ESRGAN-crunch an already-HD person (cartoon look)
                if max(person_img.size) >= 768:
                    print(f"[VTON] stage=2 skip person ESRGAN (already {person_img.size})")
                    upscaler_used = "skipped_hd"
                else:
                    person_img = self.upscaler.enhance(person_img)
                    upscaler_used = "Real-ESRGAN" if self.upscaler.model else "bicubic"
                gw, gh = garment_img.size
                if max(gw, gh) < 512:
                    garment_img = self.upscaler.enhance_garment(garment_img)
            else:
                upscaler_used = "skipped"
            garment_img = self._isolate_garment(garment_img)
            upscale_path = self._save_stage_image(person_img, stage_dir, "stage_2_upscaled_person.png")
            self._record_stage(
                stages, 2, "Image Enhancement", "success",
                f"Person {person_before} → {person_img.size}, garment {garment_before} → {garment_img.size}",
                (time.time() - t0) * 1000,
                upscale_path,
                {"upscaler": upscaler_used, "enable_upscale": enable_upscale},
                job_id=job_id,
            )
            jlog.stage_ok(
                2, "Image Enhancement",
                f"upscaler={upscaler_used} person={person_img.size}",
                (time.time() - t0) * 1000,
            )

            person_vton = person_img.resize((VTON_WIDTH, VTON_HEIGHT), Image.LANCZOS)
            garment_vton = self._prepare_garment(garment_img, VTON_WIDTH, VTON_HEIGHT)

            best_result = None
            best_score = 0
            attempts = 0
            max_attempts = settings.MAX_RETRY_ATTEMPTS
            last_preprocessing = None
            keep_mask_vis = None

            for attempt in range(max_attempts):
                attempts += 1
                current_seed = seed + attempt
                print(f"[VTON] job={job_id} attempt={attempt + 1}/{max_attempts} seed={current_seed}")
                jlog.info(f"Attempt {attempt + 1}/{max_attempts} seed={current_seed}")

                # ── STAGE 3: Preprocessing ──
                _progress(f"Stage 3/7: Preprocessing (attempt {attempt + 1})")
                jlog.stage_start(3, "Preprocessing", f"attempt {attempt + 1}")
                t0 = time.time()
                print(f"[VTON] job={job_id} stage=3 preprocess")
                from app.stages.stage3_preprocessing import PreprocessingProcessor
                sleeve_guess = PreprocessingProcessor.infer_sleeve_from_text(
                    garment_description, category
                )
                preprocessing = self.preprocessor.run(
                    person_image=person_vton,
                    category=category,
                    width=VTON_WIDTH,
                    height=VTON_HEIGHT,
                    sleeve_length=sleeve_guess,
                )
                last_preprocessing = preprocessing
                saved_debug = self._save_debug_images(
                    stage_dir, dict(preprocessing.debug_images), person_vton
                )
                self._record_stage(
                    stages, 3, "Preprocessing (DWPose+Mask2Former)", "success",
                    "Dual-mask parsing, DWPose skeleton, ViT-Matting hair alpha, DensePose",
                    (time.time() - t0) * 1000,
                    saved_debug.get("human_parsing"),
                    {
                        "maps": saved_debug,
                        "dual_mask": True,
                        "labels": {
                            "semantic_mask": "Custom classes (Jewelry, Pallu, Dupatta)",
                            "controlnet_mask": "LIP-mapped geometry for IDM-VTON",
                            "hair_alpha": "Soft ViT-Matting hair matte",
                        },
                    },
                    job_id=job_id,
                )
                jlog.stage_ok(3, "Preprocessing", "DWPose+Mask2Former+ViT-Matting", (time.time() - t0) * 1000)
                self._clear_vram()

                # ── STAGE 4: IDM-VTON (DINOv2 + PuLID) ──
                _progress(f"Stage 4/7: Generating try-on (attempt {attempt + 1})")
                jlog.stage_start(4, "IDM-VTON", f"attempt {attempt + 1} seed={current_seed}")
                t0 = time.time()
                print(f"[VTON] job={job_id} stage=4 idm-vton")
                engine_out = self.idm_vton.process(
                    person_img=person_vton,
                    garment_img=garment_vton,
                    preprocessing=preprocessing,
                    category=category,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    seed=current_seed,
                    garment_description=garment_description,
                    progress_callback=lambda msg, _a=attempt: _progress(
                        f"Stage 4/7 (attempt {_a + 1}): {msg}"
                    ),
                )
                self._clear_vram()
                tryon_raw = engine_out.image
                vton_path = self._save_stage_image(
                    tryon_raw, stage_dir, f"stage_4_tryon_raw_attempt_{attempt + 1}.png"
                )
                idm_status = "success" if engine_out.success else "error"
                idm_analysis = (
                    f"Garment transfer seed={current_seed}, steps={num_inference_steps}"
                    if engine_out.success
                    else f"IDM-VTON failed: {engine_out.error or 'unknown error'}"
                )
                if not engine_out.success:
                    jlog.error(f"Stage 4 IDM-VTON failed: {engine_out.error or 'unknown'}")
                else:
                    jlog.stage_ok(4, "IDM-VTON", f"seed={current_seed}", (time.time() - t0) * 1000)
                self._record_stage(
                    stages, 4, "IDM-VTON (DINOv2+PuLID)", idm_status,
                    idm_analysis,
                    (time.time() - t0) * 1000,
                    vton_path,
                    {
                        "attempt": attempt + 1,
                        "seed": current_seed,
                        "dinov2": True,
                        "pulid": settings.ENABLE_PULID,
                        "idm_success": engine_out.success,
                        "idm_error": engine_out.error,
                    },
                    job_id=job_id,
                )

                # ── STAGE 5: Union-mask original-base blend ──
                # Paste IDM garment in (old ∪ new) − identity; body/face/bg unchanged.
                _progress("Stage 5/7: Union-mask blend")
                jlog.stage_start(5, "UnionMaskBlend", f"attempt {attempt + 1}")
                t0 = time.time()
                tryon_at_orig = tryon_raw.resize(original_size, Image.LANCZOS)
                parse_for_blend = preprocessing.controlnet_mask
                hair_for_blend = preprocessing.hair_alpha
                inpaint_for_blend = getattr(preprocessing, "inpaint_mask", None)
                # Resize inpaint to original canvas if present
                if inpaint_for_blend is not None and inpaint_for_blend.size != original_size:
                    inpaint_for_blend = inpaint_for_blend.resize(original_size, Image.NEAREST)
                tryon_result = self.parsing_compositor.composite(
                    original=original_person,
                    tryon_result=tryon_at_orig,
                    model_parse=parse_for_blend,
                    category=category,
                    hair_alpha=hair_for_blend,
                    edge_feather_px=6,
                    keypoints=getattr(preprocessing, "keypoints", None),
                    inpaint_mask=inpaint_for_blend,
                )
                keep_mask_vis = self.parsing_compositor.build_keep_mask_visualization(
                    parse_for_blend,
                    category,
                    original_size,
                    original=original_person,
                    tryon_result=tryon_at_orig,
                    keypoints=getattr(preprocessing, "keypoints", None),
                    inpaint_mask=inpaint_for_blend,
                )
                orig_matched = original_person

                if (
                    settings.ENABLE_FACE_RESTORE
                    and self.enable_face_restore
                    and enable_face_restore
                    and self.face_restorer
                    and getattr(self.face_restorer, "is_available", False)
                ):
                    tryon_result = self.face_restorer.restore(
                        original_face=orig_matched,
                        tryon_result=tryon_result,
                        similarity_threshold=settings.FACE_SIMILARITY_THRESHOLD,
                    )

                if settings.ENABLE_SKIN_CORRECTION and category in ("saree", "lehenga", "dresses"):
                    tryon_result = self.skin_corrector.correct(
                        original=orig_matched,
                        generated=tryon_result,
                        semantic_mask=parse_for_blend,
                        strength=min(settings.SKIN_CORRECTION_STRENGTH, 0.25),
                    )

                composite_path = self._save_stage_image(
                    tryon_result, stage_dir, f"stage_5_composite_attempt_{attempt + 1}.png"
                )
                self._record_stage(
                    stages, 5, "UnionMaskBlend", "success",
                    "Original base + IDM in (old∪new garment)−face/hair/hands/neck; no ghost sleeves",
                    (time.time() - t0) * 1000,
                    composite_path,
                    {"keep_mask": str(self._save_stage_image(keep_mask_vis, stage_dir, "preprocess_keep_mask.png"))},
                    job_id=job_id,
                )
                jlog.stage_ok(5, "UnionMaskBlend", "union−identity original-base", (time.time() - t0) * 1000)

                # ── STAGE 6: Restore exact original size (no tone crunch) ──
                _progress("Stage 6/7: Restore original size")
                jlog.stage_start(6, "Resize", f"attempt {attempt + 1}")
                t0 = time.time()
                if tryon_result.size != original_size:
                    sr_result = tryon_result.resize(original_size, Image.LANCZOS)
                else:
                    sr_result = tryon_result
                self._clear_vram()
                sr_path = self._save_stage_image(
                    sr_result, stage_dir, f"stage_6_upscale_attempt_{attempt + 1}.png"
                )
                self._record_stage(
                    stages, 6, "Resize", "success",
                    f"Lanczos to original {original_size[0]}x{original_size[1]} (no ESRGAN reprocess)",
                    (time.time() - t0) * 1000,
                    sr_path,
                    {"original_size": list(original_size)},
                    job_id=job_id,
                )
                jlog.stage_ok(6, "Resize", f"target={original_size}", (time.time() - t0) * 1000)

                # ── STAGE 7: Quality Check ──
                if self.enable_quality_check and self.quality_checker:
                    jlog.stage_start(7, "Quality Check", f"attempt {attempt + 1}")
                    t0 = time.time()
                    quality_result = self.quality_checker.check(
                        original=orig_matched,
                        result=sr_result,
                        pose_map=preprocessing.keypoints,
                    )
                    score = quality_result["overall_score"]
                    q_status = "success" if score >= settings.QUALITY_THRESHOLD else "warning"
                    self._record_stage(
                        stages, 7, "Quality Check", q_status,
                        f"Score {score:.3f} (threshold {settings.QUALITY_THRESHOLD})",
                        (time.time() - t0) * 1000,
                        sr_path,
                        quality_result,
                        job_id=job_id,
                    )
                    jlog.info(f"Quality score={score:.3f} threshold={settings.QUALITY_THRESHOLD}")
                    jlog.stage_ok(7, "Quality Check", f"score={score:.3f}", (time.time() - t0) * 1000)

                    if attempt == 0 or score > best_score:
                        result["quality_details"] = quality_result

                    if score >= settings.QUALITY_THRESHOLD:
                        best_result = sr_result
                        best_score = score
                        break

                    if score > best_score:
                        best_result = sr_result
                        best_score = score
                    if attempt + 1 < max_attempts:
                        jlog.warning(f"Quality below threshold ({score:.3f}) — retrying")
                    else:
                        jlog.warning(
                            f"Quality below threshold ({score:.3f}) — keeping best "
                            f"(max attempts={max_attempts})"
                        )
                else:
                    best_result = sr_result
                    best_score = 1.0
                    self._record_stage(
                        stages, 7, "Quality Check", "skipped", "Disabled", 0,
                        job_id=job_id,
                    )
                    jlog.info("Stage 7 Quality Check skipped")
                    break

            if best_result is None:
                raise RuntimeError("All attempts failed to produce valid result")

            output_path = output_dir / f"{job_id}_final.{output_format}"
            best_result.save(output_path, quality=95 if output_format != "png" else None)
            final_stage_path = self._save_stage_image(best_result, stage_dir, "stage_final_result.png")
            result["result_path"] = str(output_path)
            result["quality_score"] = best_score

            # Stage 8 (Multi-view) DISABLED — compute saved for core photorealism
            self._record_stage(
                stages, 8, "Multi-View (Zero123)", "skipped",
                "Disabled — focusing on core try-on photorealism", 0,
                final_stage_path,
                job_id=job_id,
            )

            result["success"] = True
            jlog.footer(True, f"result={output_path} score={best_score:.3f}")
            print(f"[VTON] job={job_id} done score={best_score:.3f} result={output_path}")

        except Exception as e:
            error_msg = f"Pipeline failed: {str(e)}"
            print(f"[VTON] job={job_id} ERROR: {error_msg}")
            traceback.print_exc()
            jlog.exception("Pipeline", e)
            jlog.footer(False, error_msg)
            result["error"] = error_msg
            stages.append({
                "stage": len(stages) + 1,
                "name": "Pipeline Error",
                "status": "error",
                "analysis": str(e),
                "duration_ms": 0,
                "output_image": None,
                "details": {},
            })

            if "best_result" in locals() and best_result is not None:
                try:
                    fallback_path = output_dir / f"{job_id}_partial.png"
                    best_result.save(fallback_path)
                    result["result_path"] = str(fallback_path)
                    result["quality_score"] = best_score if "best_score" in locals() else 0
                except Exception:
                    pass

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return result

    def run_hybrid(
        self,
        person_path: str,
        garment_path: str,
        category: str = "upper_body",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = 42,
        enable_upscale: bool = False,
        enable_face_restore: bool = True,
        output_format: str = "png",
        job_id: str = None,
        garment_description: str = "",
    ) -> Dict[str, Any]:
        """Hybrid path: NEW_ENGINE stages 1–3 → glamtech IDM stages 4–5 (+6/7).

        Normal ``run()`` is unchanged. This path replaces glamtech's inpaint mask
        with NEW_ENGINE's smart mask while still using glamtech DensePose/DWPose
        conditioning required by IDM-VTON.
        """
        from app.stages.new_engine_bridge import (
            apply_mask_to_preprocessing,
            map_new_engine_category,
            mask_to_vton_size,
            publish_artifacts_to_job,
            run_new_engine,
        )
        from app.stages.stage5_hand_paste import post_paste_back_hands

        job_id = job_id or str(int(time.time()))
        jlog = get_job_logger(job_id)
        output_dir = settings.OUTPUTS_DIR.resolve()
        stage_dir = self._stage_dir(job_id)
        os.makedirs(output_dir, exist_ok=True)
        ne_dir = stage_dir / "new_engine_raw"

        def _progress(msg: str):
            update_job(job_id, status="running", progress=msg)

        stages: list = []
        analysis_bundle: Dict[str, Any] = {"pipeline": "hybrid_new_engine_1_3"}
        result = {
            "success": False,
            "result_path": None,
            "quality_score": None,
            "multiview_paths": None,
            "quality_details": {},
            "analysis": analysis_bundle,
            "stages": stages,
            "job_id": job_id,
            "log_path": str(jlog.log_path),
            "error": None,
        }

        try:
            jlog.header("Hybrid VTON — NEW_ENGINE 1–3 + IDM 4–5")
            print(f"[VTON-HYBRID] job={job_id} start")
            update_job(job_id, status="running", progress="Starting hybrid pipeline")

            person_img = Image.open(person_path).convert("RGB")
            garment_img = Image.open(garment_path).convert("RGB")
            original_person = person_img.copy()
            original_size = person_img.size

            # ── STAGE 1–3: NEW_ENGINE ──
            _progress("Stage 1–3/7: NEW_ENGINE person + garment + smart mask")
            jlog.stage_start(1, "NEW_ENGINE Stages 1-3")
            t0 = time.time()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            ne = run_new_engine(person_path, garment_path, ne_dir, device=device)
            published = publish_artifacts_to_job(ne, stage_dir)
            analysis_bundle["new_engine"] = ne.get("analysis") or {}
            analysis_bundle["artifacts"] = {
                k: f"/outputs/{job_id}/new_engine/{Path(v).name}"
                for k, v in published.items()
                if k != "analysis_json"
            }

            ne_cat = (ne.get("attributes") or {}).get("category")
            category = map_new_engine_category(ne_cat, category)
            analysis_bundle["mapped_category"] = category
            ne_attrs = ne.get("attributes") or {}
            idm_garment_description = (garment_description or "").strip()
            if not idm_garment_description:
                idm_garment_description = (ne_attrs.get("caption") or "").strip()
            # Prefer bridge-normalized neck/sleeve (outerwear → high collar).
            ne_analysis = ne.get("analysis") or {}
            neck_for_prompt = ne_analysis.get("neck") or ne_attrs.get("neck")
            sleeve_for_prompt = ne_analysis.get("sleeve") or ne_attrs.get("sleeve")
            length_for_prompt = ne_analysis.get("length") or ne_attrs.get("length")
            description_parts = [
                sleeve_for_prompt,
                neck_for_prompt,
                length_for_prompt,
                ne_attrs.get("category"),
            ]
            attribute_description = " ".join(
                str(part).replace("_", " ")
                for part in description_parts
                if part and str(part).lower() not in {"unknown", "none"}
            )
            neck_l = str(neck_for_prompt or "").lower()
            neck_shape_cue = {
                "high": "with the garment's exact high stand-up collar",
                "turtle": "with the garment's exact turtleneck collar",
                "mock": "with the garment's exact mock-neck collar",
                "v_neck": "with the garment's exact V-neckline",
                "collar": "with the garment's exact shirt collar",
                "round": "with the garment's exact round crew neckline",
                "scoop": "with the garment's exact scoop neckline",
            }.get(neck_l, "matching the product garment neckline exactly")
            # Florence captions often omit sleeve length. Always put the
            # structured sleeve/neck attributes first so IDM receives them.
            if attribute_description:
                idm_garment_description = (
                    f"{attribute_description}. {idm_garment_description}"
                    if idm_garment_description
                    else attribute_description
                )
            if not idm_garment_description:
                idm_garment_description = "upper body garment"
            idm_garment_description = (
                f"{idm_garment_description}, {neck_shape_cue}, "
                "full natural garment size covering the torso to the correct hem"
            ).strip(", ")
            analysis_bundle["garment_description"] = idm_garment_description

            # Record as stages 1, 2, 3 for the test1 timeline.
            self._record_stage(
                stages, 1, "NEW_ENGINE Person Understanding", "success",
                "SCHP parse + DWPose + face/hair/hands",
                (ne.get("elapsed_ms") or 0) * 0.35,
                published.get("person_parsing"),
                {
                    "maps": {
                        k: published[k]
                        for k in ("person_parsing", "person_pose", "person_face", "person_hands")
                        if k in published
                    },
                    "engine": "NEW_ENGINE",
                },
                job_id=job_id,
            )
            self._record_stage(
                stages, 2, "NEW_ENGINE Garment Understanding", "success",
                f"category={ne_cat} sleeve={ne.get('attributes', {}).get('sleeve')} "
                f"neck={ne.get('attributes', {}).get('neck')}",
                (ne.get("elapsed_ms") or 0) * 0.30,
                published.get("garment_segmentation") or published.get("garment_rgba"),
                {
                    "maps": {
                        k: published[k]
                        for k in ("garment_segmentation", "garment_rgba")
                        if k in published
                    },
                    "attributes": ne.get("attributes") or {},
                    "engine": "NEW_ENGINE",
                },
                job_id=job_id,
            )
            stats = ne.get("analysis") or {}
            self._record_stage(
                stages, 3, "NEW_ENGINE Smart Mask", "success",
                f"Editable {stats.get('editable_pct')}% | Protected {stats.get('protected_pct')}% "
                f"| sleeve={stats.get('sleeve')} neck={stats.get('neck')}",
                (ne.get("elapsed_ms") or 0) * 0.35,
                published.get("mask_visualization") or published.get("final_mask"),
                {
                    "maps": {
                        k: published[k]
                        for k in (
                            "mask_visualization",
                            "final_mask",
                            "protected_mask",
                            "editable_mask",
                            "composite_mask",
                            "tight_hand_mask",
                        )
                        if k in published
                    },
                    "editable_pct": stats.get("editable_pct"),
                    "protected_pct": stats.get("protected_pct"),
                    "sleeve": stats.get("sleeve"),
                    "neck": stats.get("neck"),
                    "engine": "NEW_ENGINE",
                },
                job_id=job_id,
            )
            jlog.stage_ok(3, "NEW_ENGINE", f"editable={stats.get('editable_pct')}%", time.time() - t0)
            self._clear_vram()

            # Optional light enhance + garment isolate (same helpers as normal path).
            if enable_upscale and max(person_img.size) < 768:
                person_img = self.upscaler.enhance(person_img)
            garment_img = self._isolate_garment(garment_img)

            person_vton = person_img.resize((VTON_WIDTH, VTON_HEIGHT), Image.LANCZOS)
            garment_vton = self._prepare_garment(garment_img, VTON_WIDTH, VTON_HEIGHT)

            # Pose/DensePose still from glamtech (required by IDM), then override mask.
            _progress("Stage 3b/7: Pose conditioning (DensePose/DWPose)")
            t0 = time.time()
            ne_sleeve = (ne.get("attributes") or {}).get("sleeve") or "unknown"
            # Normalize the same way NEW_ENGINE mask generator does for outerwear.
            if ne_sleeve in {"", "unknown", "none"} and (ne.get("attributes") or {}).get("category") in {
                "jacket", "coat", "hoodie", "sweater"
            }:
                ne_sleeve = "full"
            preprocessing = self.preprocessor.run(
                person_image=person_vton,
                category=category,
                width=VTON_WIDTH,
                height=VTON_HEIGHT,
                sleeve_length=ne_sleeve,
            )
            tight_hands = ne.get("tight_hand_mask")
            sleeve_protect = ne.get("distal_arm_protect") or tight_hands
            inpaint, mask_gray = mask_to_vton_size(
                ne["final_mask"],
                VTON_WIDTH,
                VTON_HEIGHT,
                original_size=original_size,
                dilate_px=9,
                protect_mask=sleeve_protect,
            )
            apply_mask_to_preprocessing(
                preprocessing,
                inpaint,
                mask_gray,
                union_with_existing=False,
                protect_mask=sleeve_protect,
                original_size=original_size,
            )
            analysis_bundle["sleeve_used"] = ne_sleeve
            ne_mask_path = self._save_stage_image(
                inpaint.convert("RGB"), stage_dir, "hybrid_new_engine_inpaint_768x1024.png"
            )
            analysis_bundle["artifacts"]["vton_inpaint_mask"] = f"/outputs/{job_id}/hybrid_new_engine_inpaint_768x1024.png"
            saved_debug = self._save_debug_images(
                stage_dir, dict(preprocessing.debug_images), person_vton
            )
            # Attach pose maps onto stage 3 details for analysis UI.
            if stages:
                details = dict(stages[-1].get("details") or {})
                maps = dict(details.get("maps") or {})
                maps.update({k: v for k, v in saved_debug.items() if k in (
                    "densepose", "dwpose_skeleton", "dwpose_overlay", "new_engine_inpaint", "inpaint_mask"
                )})
                maps["vton_inpaint_mask"] = ne_mask_path
                details["maps"] = maps
                details["pose_backend"] = "glamtech DensePose+DWPose (IDM conditioning)"
                stages[-1]["details"] = details
                update_job(job_id, stages=list(stages))
            self._clear_vram()

            best_result = None
            best_score = 0.0
            max_attempts = settings.MAX_RETRY_ATTEMPTS

            for attempt in range(max_attempts):
                current_seed = seed + attempt
                _progress(f"Stage 4/7: IDM-VTON (attempt {attempt + 1})")
                jlog.stage_start(4, "IDM-VTON", f"hybrid seed={current_seed}")
                t0 = time.time()
                engine_out = self.idm_vton.process(
                    person_img=person_vton,
                    garment_img=garment_vton,
                    preprocessing=preprocessing,
                    category=category,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    seed=current_seed,
                    garment_description=idm_garment_description,
                    progress_callback=lambda msg, _a=attempt: _progress(
                        f"Stage 4/7 (attempt {_a + 1}): {msg}"
                    ),
                )
                self._clear_vram()
                tryon_raw = engine_out.image
                vton_path = self._save_stage_image(
                    tryon_raw, stage_dir, f"stage_4_tryon_raw_attempt_{attempt + 1}.png"
                )
                idm_status = "success" if engine_out.success else "error"
                self._record_stage(
                    stages, 4, "IDM-VTON (DINOv2+PuLID)", idm_status,
                    f"Hybrid mask + seed={current_seed}, steps={num_inference_steps}"
                    if engine_out.success
                    else f"IDM-VTON failed: {engine_out.error or 'unknown'}",
                    (time.time() - t0) * 1000,
                    vton_path,
                    {
                        "attempt": attempt + 1,
                        "seed": current_seed,
                        "hybrid_mask": True,
                        "idm_success": engine_out.success,
                    },
                    job_id=job_id,
                )
                if not engine_out.success:
                    raise RuntimeError(engine_out.error or "IDM-VTON failed")

                _progress("Stage 5/7: Union-mask blend")
                t0 = time.time()
                tryon_at_orig = tryon_raw.resize(original_size, Image.LANCZOS)
                inpaint_for_blend = preprocessing.inpaint_mask
                if inpaint_for_blend is not None and inpaint_for_blend.size != original_size:
                    inpaint_for_blend = inpaint_for_blend.resize(original_size, Image.NEAREST)
                tryon_result = self.parsing_compositor.composite(
                    original=original_person,
                    tryon_result=tryon_at_orig,
                    model_parse=preprocessing.controlnet_mask,
                    category=category,
                    hair_alpha=preprocessing.hair_alpha,
                    edge_feather_px=6,
                    keypoints=getattr(preprocessing, "keypoints", None),
                    inpaint_mask=inpaint_for_blend,
                    high_neck=str(ne_attrs.get("neck") or "").lower()
                    in {"high", "turtle", "turtleneck", "mock"},
                )
                if (
                    settings.ENABLE_FACE_RESTORE
                    and self.enable_face_restore
                    and enable_face_restore
                    and self.face_restorer
                    and getattr(self.face_restorer, "is_available", False)
                ):
                    tryon_result = self.face_restorer.restore(
                        original_face=original_person,
                        tryon_result=tryon_result,
                        similarity_threshold=settings.FACE_SIMILARITY_THRESHOLD,
                    )

                # Atomic hand fidelity: paste original hands after generation.
                if tight_hands is not None:
                    # Zero dilation: any padding pastes back old-garment pixels
                    # trapped between fingers (finger-area bleed).
                    tryon_result = post_paste_back_hands(
                        tryon_result,
                        original_person,
                        tight_hands,
                        original_size=original_size,
                        paste_dilate_px=0,
                        feather_ksize=3,
                    )

                composite_path = self._save_stage_image(
                    tryon_result, stage_dir, f"stage_5_composite_attempt_{attempt + 1}.png"
                )
                self._record_stage(
                    stages, 5, "UnionMaskBlend+HandPaste", "success",
                    "Original base + IDM NE mask + post-paste-back hands",
                    (time.time() - t0) * 1000,
                    composite_path,
                    {"hybrid_mask": True, "hand_paste_back": tight_hands is not None},
                    job_id=job_id,
                )

                # Stage 5.1 — always resize the composite back to the source
                # person resolution (no upscaler, just Lanczos).
                _progress("Stage 5.1/7: Resize to original size")
                t0 = time.time()
                if tryon_result.size != original_size:
                    tryon_result = tryon_result.resize(original_size, Image.LANCZOS)
                stage51_path = self._save_stage_image(
                    tryon_result,
                    stage_dir,
                    f"stage_5_1_resize_original_attempt_{attempt + 1}.png",
                )
                self._record_stage(
                    stages, 5.1, "ResizeToOriginal", "success",
                    f"Lanczos resize to original {original_size[0]}x{original_size[1]}",
                    (time.time() - t0) * 1000,
                    stage51_path,
                    {"original_size": list(original_size), "stage": "5.1"},
                    job_id=job_id,
                )

                _progress("Stage 6/7: Finalize output size")
                t0 = time.time()
                sr_result = tryon_result
                sr_path = self._save_stage_image(
                    sr_result, stage_dir, f"stage_6_upscale_attempt_{attempt + 1}.png"
                )
                self._record_stage(
                    stages, 6, "OutputReady", "success",
                    f"Output at original {original_size[0]}x{original_size[1]}",
                    (time.time() - t0) * 1000,
                    sr_path,
                    {"original_size": list(original_size)},
                    job_id=job_id,
                )

                if self.enable_quality_check and self.quality_checker:
                    t0 = time.time()
                    quality_result = self.quality_checker.check(
                        original=original_person,
                        result=sr_result,
                        pose_map=preprocessing.keypoints,
                    )
                    score = quality_result["overall_score"]
                    q_status = "success" if score >= settings.QUALITY_THRESHOLD else "warning"
                    self._record_stage(
                        stages, 7, "Quality Check", q_status,
                        f"Score {score:.3f} (threshold {settings.QUALITY_THRESHOLD})",
                        (time.time() - t0) * 1000,
                        sr_path,
                        quality_result,
                        job_id=job_id,
                    )
                    result["quality_details"] = quality_result
                    analysis_bundle["quality"] = {
                        "score": score,
                        "threshold": settings.QUALITY_THRESHOLD,
                    }
                    if score >= settings.QUALITY_THRESHOLD:
                        best_result, best_score = sr_result, score
                        break
                    if score > best_score:
                        best_result, best_score = sr_result, score
                else:
                    best_result, best_score = sr_result, 1.0
                    self._record_stage(
                        stages, 7, "Quality Check", "skipped", "Disabled", 0, job_id=job_id
                    )
                    break

            if best_result is None:
                raise RuntimeError("Hybrid pipeline produced no result")

            output_path = output_dir / f"{job_id}_final.{output_format}"
            best_result.save(output_path, quality=95 if output_format != "png" else None)
            final_stage_path = self._save_stage_image(best_result, stage_dir, "stage_final_result.png")
            result["result_path"] = str(output_path)
            result["quality_score"] = best_score
            analysis_bundle["final"] = {
                "result_path": f"/outputs/{job_id}_final.{output_format}",
                "quality_score": best_score,
            }

            # Side-by-side analysis panel image: person | mask overlay | final
            try:
                analysis_panel = self._build_hybrid_analysis_panel(
                    original_person, ne["final_mask"], best_result, stats
                )
                panel_path = self._save_stage_image(
                    analysis_panel, stage_dir, "hybrid_analysis_panel.png"
                )
                analysis_bundle["artifacts"]["analysis_panel"] = (
                    f"/outputs/{job_id}/hybrid_analysis_panel.png"
                )
                self._record_stage(
                    stages, 8, "Output Analysis", "success",
                    "Person vs NEW_ENGINE mask vs final try-on",
                    0,
                    panel_path,
                    {"analysis": analysis_bundle},
                    job_id=job_id,
                )
            except Exception as panel_err:
                print(f"[VTON-HYBRID] analysis panel skipped: {panel_err}")
                final_stage_path = final_stage_path  # noqa: F841

            result["success"] = True
            result["analysis"] = analysis_bundle
            jlog.footer(True, f"hybrid result={output_path} score={best_score:.3f}")
            print(f"[VTON-HYBRID] job={job_id} done score={best_score:.3f}")

        except Exception as e:
            error_msg = f"Hybrid pipeline failed: {str(e)}"
            print(f"[VTON-HYBRID] job={job_id} ERROR: {error_msg}")
            traceback.print_exc()
            jlog.exception("HybridPipeline", e)
            jlog.footer(False, error_msg)
            result["error"] = error_msg
            stages.append({
                "stage": len(stages) + 1,
                "name": "Pipeline Error",
                "status": "error",
                "analysis": str(e),
                "duration_ms": 0,
                "output_image": None,
                "details": {},
            })
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return result

    @staticmethod
    def _build_hybrid_analysis_panel(
        person: Image.Image,
        mask: Image.Image,
        final: Image.Image,
        stats: Dict[str, Any],
    ) -> Image.Image:
        """Three-panel analysis: original | editable overlay | final."""
        import cv2

        target_h = 512
        def _fit(img: Image.Image) -> np.ndarray:
            w, h = img.size
            scale = target_h / max(h, 1)
            nw = max(1, int(w * scale))
            return np.array(img.resize((nw, target_h), Image.LANCZOS).convert("RGB"))

        p = _fit(person)
        f = _fit(final)
        m = mask.resize(person.size, Image.NEAREST)
        m = np.array(m.resize((p.shape[1], p.shape[0]), Image.NEAREST))
        overlay = p.copy()
        red = np.zeros_like(overlay)
        red[:, :] = (220, 40, 40)
        alpha = (m > 127).astype(np.float32)[..., None] * 0.45
        overlay = (overlay.astype(np.float32) * (1 - alpha) + red.astype(np.float32) * alpha).astype(np.uint8)

        gap = np.full((target_h, 8, 3), 20, dtype=np.uint8)
        panel = np.concatenate([p, gap, overlay, gap, f], axis=1)
        # Caption bar
        bar = np.full((36, panel.shape[1], 3), 18, dtype=np.uint8)
        label = (
            f"editable={stats.get('editable_pct')}%  "
            f"sleeve={stats.get('sleeve')}  neck={stats.get('neck')}  "
            f"cat={stats.get('garment_category')}"
        )
        cv2.putText(bar, label[:90], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        panel = np.concatenate([bar, panel], axis=0)
        return Image.fromarray(panel)

    def cleanup(self):
        print("🧹 Cleaning up pipeline resources...")
        for name, stage in [
            ("Preprocessor", self.preprocessor),
            ("IDM-VTON", self.idm_vton),
            ("Face Restorer", self.face_restorer),
            ("Super-Resolution", self.super_resolution),
        ]:
            if stage and hasattr(stage, "cleanup"):
                try:
                    stage.cleanup()
                    print(f"   ✅ {name} cleaned up")
                except Exception as e:
                    print(f"   ⚠️ {name} cleanup error: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("✅ Pipeline cleanup complete")
