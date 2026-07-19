# NEW_ENGINE — VTON Preprocessing (Stages 1–3)

Person/garment understanding and smart inpaint-mask generation for the
GlamTech hybrid virtual try-on pipeline. NEW_ENGINE produces the masks and
attributes; `glamtech-vton` consumes them and runs IDM-VTON (Stage 4) and
compositing (Stage 5).

## Complete Pipeline Architecture

```
                       ┌──────────────────────────────┐
 person image ───────► │ STAGE 1: Person Understanding │
                       │  • SCHP LIP parsing (20 labels)│
                       │  • DWPose 2D keypoints         │
                       │  • InsightFace face bbox/lms   │
                       │  • Hair mask (SCHP + color)    │
                       │  • MediaPipe tight hand hulls  │
                       └───────────────┬───────────────┘
                                       │ parse_map, keypoints,
                                       │ face, hair, hands
                       ┌───────────────▼───────────────┐
 garment image ──────► │ STAGE 2: Garment Understanding │
                       │  • Letterboxed load (no crop,  │
                       │    no stretch — logos intact)  │
                       │  • BiRefNet segmentation       │
                       │    (rembg → GrabCut fallbacks) │
                       │  • Florence-2 attributes       │
                       │    (category/sleeve/neck) with │
                       │    shape-based fallback        │
                       └───────────────┬───────────────┘
                                       │ garment mask, RGBA,
                                       │ attributes
                       ┌───────────────▼───────────────┐
                       │ STAGE 3: Smart Mask Generator  │
                       │  • PROTECTED: face, hair, hands│
                       │    distal arms per sleeve type │
                       │  • GARMENT REGION by category  │
                       │    + old-sleeve clear corridor │
                       │  • Neck always EDITABLE (target│
                       │    garment defines neckline)   │
                       │  • HARD category restriction:  │
                       │    upper never edits legs/pants│
                       │    lower never edits torso/arms│
                       │  • EDITABLE = region − protected│
                       └───────────────┬───────────────┘
                                       │ final_mask, tight_hand_mask,
                                       │ distal_arm_protect, attrs
                  ┌────────────────────▼─────────────────────┐
                  │ glamtech-vton bridge (new_engine_bridge)  │
                  │  remaps masks to 768×1024, re-asserts     │
                  │  protected zones after resize/dilation    │
                  └────────────────────┬─────────────────────┘
                       ┌───────────────▼───────────────┐
                       │ STAGE 4: IDM-VTON (SDXL)       │
                       │  inpaints EDITABLE region only │
                       └───────────────┬───────────────┘
                       ┌───────────────▼───────────────┐
                       │ STAGE 5: Parsing Composite     │
                       │  • union blend (old ∩ mask ∪ new)│
                       │  • identity protect (face/hair/ │
                       │    hands)                       │
                       │  • GHOST ERASER: color-matched  │
                       │    old-garment fringes outside  │
                       │    the union are inpainted away │
                       │  • tight-hand paste-back (0px   │
                       │    dilation — no finger bleed)  │
                       └────────────────────────────────┘
```

## Stage details

### Stage 1 — Person understanding (`person_extractor.py`)
- **SCHP (LIP)** semantic parse: hair, face, upper clothes, coat, dress,
  pants, skirt, arms, legs, shoes.
- **DWPose** keypoints drive sleeve cutoffs, collar ROI, and arm corridors.
- **MediaPipe hands** produce atomic tight hand hulls — protected as one
  unit so fingers over the garment are never shredded.
- Results are cached per image hash (`PERSON_CACHE_VERSION`).

### Stage 2 — Garment understanding (`garment_extractor.py`)
- Images are **letterboxed** to 384×512 (aspect preserved, median border
  color padding). Prints and logos keep their true position and shape.
- **BiRefNet** (`ZhengPeng7/BiRefNet`, 1024px inference) is the primary
  segmenter — it reliably separates white/pale garments from white
  backgrounds. Fallback order: rembg → GrabCut with background prior.
- **Florence-2** captioning extracts category / sleeve / neck; a geometric
  shape analyzer is used when Florence-2 cannot load.
- Results are cached per image hash (`GARMENT_CACHE_VERSION`).

### Stage 3 — Smart mask generation (`mask_generator.py`)
- **Editable follows the target garment**, not the current clothing:
  sleeve cutoff ratios (sleeveless 0.0 → full 1.0) decide how much arm is
  paintable; old longer sleeves beyond the cutoff are cleared so IDM can
  reveal skin.
- **Neck is always editable** for upper garments — the target garment
  defines the neckline (fixes ghost collars and locked necklines).
- **Hard category restriction**: an upper-body garment can never paint
  legs/pants/skirt/shoes pixels; a lower-body garment can never paint
  torso/arm pixels. The restriction is re-asserted after every dilation
  and refinement step.
- Exports `distal_arm_protect` and `tight_hand_mask` so the bridge can
  re-carve protected pixels after resizing to IDM resolution.

## How IDM-VTON is controlled

IDM-VTON (in `glamtech-vton`) is steered by four levers:

| Lever | Where | Effect |
|---|---|---|
| Inpaint mask | NEW_ENGINE `final_mask` via bridge | The only pixels IDM may change. Everything about ghosting/bleed control starts here. |
| Prompts | `app/models/idm_vton_engine.py` | Positive prompt demands exact logo/print/texture placement; negative prompt bans tattoos, body art, duplicate collars/hems, altered logos. |
| Garment reference | `_isolate_garment` + `_prepare_garment` | Background removed (rembg → BiRefNet), letterboxed onto neutral gray — DINOv2/IP-Adapter sees the full, undistorted garment. |
| Sampler params | API request | `num_inference_steps` (30 default), `guidance_scale` (2.0), `seed`. Higher guidance = stronger prompt adherence; retries bump the seed. |

## Usage

```bash
pip install -r requirements.txt

# All three stages
python pipeline.py --person inputs/person1.jpg --garment inputs/garment.jpg

# As used by the hybrid server (JSON manifest output)
python run_all_models.py --person p.jpg --garment g.jpg --output out_dir
```

## Output structure

```
output/<person>_<garment>/
├── stage1_person/   01_parsing.png … 05_hands.png
├── stage2_garment/  01_segmentation.png, 03_garment_rgba.png
└── stage3_mask/     01_protected_mask.png, 02_editable_mask.png,
                     04_final_mask.png, 06_tight_hand_mask.png,
                     07_distal_arm_protect.png, mask_visualization.png,
                     *.npy (exact binary masks for the bridge)
```

## GPU memory

Models load sequentially and unload after each stage (fits 6 GB GPUs;
BiRefNet peaks ~2.5 GB during Stage 2).

## Cache versioning

`PERSON_CACHE_VERSION` / `GARMENT_CACHE_VERSION` in `config.py` must be
bumped whenever inference or masking rules change, otherwise stale cached
masks will silently be reused.
