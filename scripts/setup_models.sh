#!/usr/bin/env bash
# Download weights needed to run the complete try-on system from a fresh clone.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_MODELS="$ROOT/server/models"
CKPT="$ROOT/server/app/third_party/idm_vton/ckpt"
mkdir -p "$SERVER_MODELS/realesrgan" \
         "$CKPT/humanparsing" "$CKPT/openpose/ckpts" "$CKPT/densepose"

need_hf() {
  if ! command -v huggingface-cli >/dev/null 2>&1; then
    pip install -q -U "huggingface_hub[cli]"
  fi
}

echo "==> [1/3] IDM-VTON (~27 GB) → $SERVER_MODELS/idm-vton"
if [[ -d "$SERVER_MODELS/idm-vton/unet" ]]; then
  echo "    already present"
else
  need_hf
  huggingface-cli download yisol/IDM-VTON --local-dir "$SERVER_MODELS/idm-vton"
fi

echo "==> [2/3] Preprocess checkpoints (humanparsing / openpose / densepose)"
# Studio layout: reuse sibling glamtech-vton ckpts when available.
SRC_CKPT="$(dirname "$ROOT")/glamtech-vton/app/third_party/idm_vton/ckpt"
if [[ -d "$SRC_CKPT/humanparsing" ]]; then
  echo "    copying from $SRC_CKPT"
  for sub in humanparsing openpose densepose; do
    if [[ -d "$SRC_CKPT/$sub" ]]; then
      mkdir -p "$CKPT/$sub"
      cp -an "$SRC_CKPT/$sub/." "$CKPT/$sub/" 2>/dev/null || true
    fi
  done
fi

# Also pull any ckpt/ shipped inside the IDM-VTON HF repo.
if [[ ! -f "$CKPT/humanparsing/parsing_lip.onnx" ]]; then
  need_hf
  echo "    fetching ckpt/ from yisol/IDM-VTON (if published)..."
  huggingface-cli download yisol/IDM-VTON \
    --include "ckpt/**" \
    --local-dir "$SERVER_MODELS/idm-vton" 2>/dev/null || true
  if [[ -d "$SERVER_MODELS/idm-vton/ckpt" ]]; then
    cp -an "$SERVER_MODELS/idm-vton/ckpt/." "$CKPT/" 2>/dev/null || true
  fi
fi

if [[ ! -f "$CKPT/humanparsing/parsing_lip.onnx" ]]; then
  echo "    WARN: humanparsing ONNX missing. Hybrid mode still works via"
  echo "    NEW_ENGINE Stage-1 SCHP; DensePose/OpenPose ckpts are optional"
  echo "    fallbacks for the original glamtech preprocess path."
fi

echo "==> [3/3] Real-ESRGAN (optional)"
if [[ ! -f "$SERVER_MODELS/realesrgan/RealESRGAN_x4.pth" ]]; then
  echo "    optional: place RealESRGAN_x4.pth in $SERVER_MODELS/realesrgan/"
fi

echo ""
echo "Done."
echo "  cd $ROOT/server && cp -n .env.example .env"
echo "  uvicorn app.main:app --host 0.0.0.0 --port 8000"
echo "  → http://localhost:8000/test1"
