# VTON Pipeline - Stages 1-3 (6GB GPU Optimized)

Virtual Try-On preprocessing pipeline with smart mask generation.

## Architecture

```
Stage 1: Person Understanding
  |-- SCHP Person Parsing (semantic segmentation)
  |-- DWPose Estimation (2D keypoints)
  |-- InsightFace (face detection + landmarks)
  |-- Hair Extraction (SCHP + color refinement)
  |-- Hand Detection (MediaPipe)

Stage 2: Garment Understanding
  |-- GrabCut + border/background prior segmentation (garment mask)
  |-- Florence-2 captioning when its compatible runtime is available
  |-- Shape-based category, sleeve, neck, and length fallback otherwise

Stage 3: Smart Mask Generator
  |-- PROTECTED mask (face, hair, hands, arms, legs)
  |-- GARMENT REGION mask (based on garment type)
  |-- EDITABLE mask (garment region - protected)
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run all stages:
```bash
python pipeline.py --person person.jpg --garment shirt.jpg
```

### Test individual stages:

**Stage 1 only (Person):**
```bash
python test_stage1.py person.jpg
```

**Stage 2 only (Garment):**
```bash
python test_stage2.py shirt.jpg
```

### Run with custom output:
```bash
python pipeline.py -p person.jpg -g shirt.jpg -o ./my_output
```

## Output Structure

```
output/
|-- person_garment/
    |-- stage1_person/
    |   |-- 01_parsing.png
    |   |-- 02_pose.png
    |   |-- 03_face.png
    |   |-- 04_hair.png
    |   |-- 05_hands.png
    |   |-- 06_combined_protected.png
    |-- stage2_garment/
    |   |-- 01_segmentation.png
    |   |-- 02_attributes.png
    |   |-- 03_garment_rgba.png
    |-- stage3_mask/
        |-- 01_protected_mask.png
        |-- 02_editable_mask.png
        |-- 03_composite_mask.png
        |-- 04_final_mask.png
        |-- 05_object_protection_mask.png  # only when an object is detected
        |-- editable_mask.npy
        |-- final_mask.npy
        |-- protected_mask.npy
```

## GPU Memory Management

The pipeline uses **sequential model loading** to fit in 6GB:
- Stage 1 models loaded -> processed -> unloaded
- Stage 2 models loaded -> processed -> unloaded
- Stage 3 is rule-based (no models needed)

Peak GPU usage: ~2GB per stage

## Model Downloads

Models are auto-downloaded on first run:
- SCHP: ~200MB
- DWPose: ~150MB
- InsightFace: ~300MB
- SAM2 weight: ~200MB (downloaded but not used until a SAM2 predictor integration is added)
- Florence-2: ~500MB (optional; requires `transformers>=4.40,<4.42`,
  `einops`, `timm`, and a supported attention runtime; the shape-based fallback
  is used if it cannot initialize).

## Mask Accuracy Notes

- Stage 3 intersects every editable result with the SCHP person silhouette
  and semantic garment labels. It does not dilate or blur that boundary, so it
  cannot add pixels outside the parsed body/clothing region.
- Face, hair, hands, exposed arms, and a face/pose-defined neck corridor are
  subtracted from the editable region. The neck corridor remains protected
  even when SCHP assigns exposed neck skin to `upper_clothes`.
- Long sleeves are editable only when the detected garment is a full-sleeve
  type. The sleeve classifier uses actual edge reach; it no longer mistakes a
  straight-cut long sleeve for sleeveless merely because the shoulders do not
  flare.
- The previous image-only phone heuristic is disabled by default because it
  could remove valid garment pixels. Enable it only after replacing it with a
  trained object detector.
- Garment cutout quality still depends on its photograph. The current fallback
  assumes a single, centered garment with visible background contrast; SAM2 is
  not yet integrated despite the downloaded checkpoint.

## Next Steps for IDM-VTON Integration

The generated masks are ready for IDM-VTON:
- `final_mask.npy` (also saved as `editable_mask.npy`) -> inpaint mask
- `person.jpg` + `garment.jpg` + `final_mask.npy` -> IDM-VTON input
# NEW_ENGINE
