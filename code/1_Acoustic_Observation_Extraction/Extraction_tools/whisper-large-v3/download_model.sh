#!/bin/bash
# Quick download script for Whisper Large v3
# Usage: bash download_model.sh

set -e

CACHE_DIR="${HF_HOME:-${HUGGINGFACE_HUB_CACHE:-$HOME/.cache/huggingface}}"
MODEL_NAME="openai/whisper-large-v3"
MODEL_DIR="${CACHE_DIR}/models/whisper-large-v3"

echo "=== Whisper Large v3 Model Download ==="
echo ""

# Check for the current Hugging Face CLI
if ! command -v hf &> /dev/null; then
    echo "hf CLI not found; installing..."
    python -m pip install -q "huggingface_hub[cli]"
fi

# Create model directory
mkdir -p "${MODEL_DIR}"

echo "Downloading model..."
echo "Model: ${MODEL_NAME}"
echo "Save to: ${MODEL_DIR}"
echo ""

# Use the current hf CLI. Downloads are resumed automatically.
echo "Using hf download"
export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}  # default: official hub
hf download \
    "${MODEL_NAME}" \
    --local-dir "${MODEL_DIR}" \
    --cache-dir "${CACHE_DIR}"

echo ""
echo "Download complete."
echo "Model path: ${MODEL_DIR}"
echo ""
echo "You can now run:"
echo "python whisper_large_v3_inference.py --audio your_audio.wav"
