# NEW_ENGINE — Complete Virtual Try-On System

Single repository: person/garment understanding (Stages 1–3) **plus** the
full GlamTech IDM-VTON server (Stages 4–5). Clone this repo, install deps,
download weights, and run the complete try-on system.

```
NEW_ENGINE/                          ← repo root
├── person_extractor.py              Stages 1–3 (preprocessing)
├── garment_extractor.py
├── mask_generator.py
├── pipeline.py / run_all_models.py
├── config.py / utils.py
├── scripts/setup_models.sh
├── inputs/                          your person & garment images
└── server/                          full try-on FastAPI app
    ├── app/                         API + IDM-VTON + composite
    ├── static/                      /test1 hybrid dashboard
    ├── models/                      download weights here (not in git)
    ├── requirements.txt
    └── .env.example
```

## Pipeline

```
Person + Garment
       │
       ▼
 Stage 1  Person (SCHP, DWPose, face, hair, MediaPipe hands)
 Stage 2  Garment (BiRefNet segment + Florence-2 attributes)
 Stage 3  Smart mask (editable / protected; neck ALWAYS editable)
       │
       ▼
 Stage 4  IDM-VTON (inpaints editable region only)
 Stage 5  Keep IDM paint; restore only face/hair/hands + unpainted
 Stage 5.1 Resize to original person resolution
       │
       ▼
     Final try-on image
```

**Neck:** never preserved. Editable mask always includes the neck corridor
shaped by the *product* neck type (round / V / high / collar). Category
words like “puffer” do **not** force a high collar.

**Stage 5:** old garment is never re-pasted. α = inpaint mask − identity.

## Run from another studio (Lightning / fresh machine)

```bash
# Clone the feature branch that has the full monorepo
git clone -b feature/vton-quality-fixes \
  https://github.com/sudipsaud-i-stem/NEW_ENGINE.git
cd NEW_ENGINE

# GPU machine with CUDA + Python 3.10/3.11 recommended (≥16 GB VRAM)
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r server/requirements.txt
pip install -r requirements.txt

# Download IDM-VTON (~27 GB) + optional preprocess ckpts
bash scripts/setup_models.sh
# If huggingface-cli asks to login:  huggingface-cli login

cp server/.env.example server/.env
# Edit server/.env if needed (MODELS_DIR=./models is correct)

cd server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open `http://<studio-host>:8000/test1`, upload person + garment, run
**Hybrid**. Put sample images under `../inputs/` if you want CLI tests.

### Quick start (same studio / already cloned)

```bash
git fetch origin && git checkout feature/vton-quality-fixes
cd NEW_ENGINE   # or your clone path
source .venv/bin/activate   # create venv first if missing
cd server && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open:

| URL | What |
|-----|------|
| http://localhost:8000/test1 | Hybrid try-on dashboard (recommended) |
| http://localhost:8000/docs | OpenAPI |
| http://localhost:8000/api/v1/health | Health |

### API test

```bash
curl -X POST http://localhost:8000/api/v1/tryon/hybrid \
  -F "person_image=@../inputs/person1.jpg" \
  -F "garment_image=@../inputs/garment.jpg"
```

Poll `/api/v1/tryon/status/{job_id}` until complete; final image is under
`server/outputs/`.

### Preprocess-only (Stages 1–3)

```bash
# from repo root, with venv active
python run_all_models.py \
  --person inputs/person1.jpg \
  --garment inputs/garment.jpg \
  --output output/demo
```

## How IDM-VTON is controlled

| Lever | Where | Effect |
|-------|--------|--------|
| Inpaint mask | Stage 3 `final_mask` via bridge | Only editable pixels change |
| Prompts | `server/app/models/idm_vton_engine.py` | Logo/print fidelity; bans tattoos / ghost layers |
| Garment reference | BiRefNet/rembg isolate + letterbox | Clean product image for DINOv2 |
| Sampler | API: steps / guidance / seed | Strength vs naturalness |

## GPU

- Recommended: ≥16 GB VRAM (L4 / A10 / 4090)
- IDM-VTON weights ~27 GB on disk; first load 15–40 min cold start
- Stages 1–3 unload models between stages (~6 GB peak each)

## Layout notes

- `server/app/stages/new_engine_bridge.py` finds the repo root and runs
  `run_all_models.py` in a subprocess — no second clone needed.
- Weight directories are gitignored. Source under `server/app/models/` **is**
  tracked (engine wrappers).
- Put your own photos in `inputs/` (that folder is gitignored by default).

## License / models

IDM-VTON and third-party weights keep their upstream licenses. This repo
ships orchestration code only.
