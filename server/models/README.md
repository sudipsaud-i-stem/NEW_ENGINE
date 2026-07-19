# Model weights (not in git)

Download these into `server/models/` before running the try-on server.

## Required

| Path | Source | Size |
|------|--------|------|
| `idm-vton/` | `huggingface-cli download yisol/IDM-VTON --local-dir models/idm-vton` | ~27 GB |
| `realesrgan/RealESRGAN_x4.pth` | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases) | ~64 MB |

## Optional / auto

- SCHP LIP, MediaPipe, DensePose, Florence-2, BiRefNet download on first run
  (or use weights already under `../models/` for preprocessing).

From the `server/` directory:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download yisol/IDM-VTON --local-dir models/idm-vton
mkdir -p models/realesrgan
# place RealESRGAN_x4.pth into models/realesrgan/
```

Or from the repo root:

```bash
bash scripts/setup_models.sh
```
