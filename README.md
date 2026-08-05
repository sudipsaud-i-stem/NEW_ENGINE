# Person-first VTON mask prep

Builds person / garment / agnostic masks for virtual try-on (does not swap clothes).

## Pipeline

0. **Person extract** — BiRefNet → SAM → GrabCut (then unload)
1. **Prep** — CLAHE / denoise / sharpen on isolated person
2. **Occluders** (optional) — Grounding DINO load → detect → unload
3. **FASHN parse** — garment + preserve masks (bounded by person)
4. **Florence-2 + SAM** — leakage fix, add-only refine, agnostic + neck bridge
7. **Composite demo** — soft alpha blend onto original background

## Setup

```bash
py -3 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
# CUDA torch (RTX / NVIDIA):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## Run

```bash
# CLI
python run_vton_prep.py samples/person.jpg -c tops -o outputs

# Debug viewer
python server.py
# http://127.0.0.1:7860
```

On 6GB GPUs leave **Enable occluders** unchecked for the fastest warm path. Turning it on is supported via sequential load/unload (slower Stage 2 only).

## Layout

```
vton_prep/              # main VTON prep package
human_mask_pipeline/    # shared parser, pose, leakage, refinement
web/                    # debug UI
samples/                # sample images
outputs/                # run artifacts (gitignored)
uploads/                # UI uploads (gitignored)
run_vton_prep.py        # CLI
server.py               # Flask viewer
```
