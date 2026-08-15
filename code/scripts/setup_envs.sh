#!/usr/bin/env bash
# Install the validated HEAR environment stack on a Linux CUDA workstation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_MODELS=0
if [[ "${1:-}" == "--skip-models" ]]; then
  SKIP_MODELS=1
elif [[ $# -gt 0 ]]; then
  echo "Usage: bash scripts/setup_envs.sh [--skip-models]" >&2
  exit 2
fi

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "[FAIL] The released HEAR pipeline is validated on Linux with CUDA GPUs." >&2
  exit 1
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "[FAIL] conda not found. Install Miniconda, then rerun this script." >&2
  exit 1
fi

CONDA="$(command -v conda)"
cd "$ROOT"

env_exists() {
  "$CONDA" env list | awk '{print $1}' | grep -qx "$1"
}

create_env() {
  local name="$1"
  local python_version="${2:-3.10}"
  if env_exists "$name"; then
    echo "[reuse] $name"
  else
    echo "[create] $name (Python $python_version)"
    "$CONDA" create -n "$name" --override-channels -c conda-forge \
      "python=${python_version}" pip -y
  fi
}

install_requirements() {
  local name="$1"
  local file="$2"
  echo "[install] $name <= environments/$file"
  PYTHONNOUSERSITE=1 "$CONDA" run -n "$name" python -m pip install -U pip
  PYTHONNOUSERSITE=1 "$CONDA" run -n "$name" python -m pip install -r "$ROOT/environments/$file"
  PYTHONNOUSERSITE=1 "$CONDA" run -n "$name" python -m pip check
}

echo "HEAR root: $ROOT"
create_env hear
install_requirements hear hear.txt

for name in preprocess whisper yamnet respiro ecapa sidon wavelet audiollm; do
  create_env "hear-${name}"
  install_requirements "hear-${name}" "hear-${name}.txt"
done

# The vendored wavelet toolkit is part of Stage 1 and is installed editable so
# its CLI imports exactly the checked-out implementation.
"$CONDA" run -n hear-wavelet python -m pip install -e \
  "$ROOT/1_Acoustic_Observation_Extraction/Extraction_tools/wavelet_prosody_toolkit-master"
"$CONDA" run -n hear-wavelet python -m pip check

# Link imageio-ffmpeg's verified binary into the preprocessing environment.
PREPROCESS_PREFIX="$($CONDA run -n hear-preprocess python -c 'import sys; print(sys.prefix)')"
FFMPEG_EXE="$($CONDA run -n hear-preprocess python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
ln -sfn "$FFMPEG_EXE" "$PREPROCESS_PREFIX/bin/ffmpeg"

# MFA remains separate because its compiled Kaldi dependencies are distributed
# by conda-forge. Install the experiment version and all Python requirements.
if ! env_exists hear-aligner; then
  "$CONDA" create -n hear-aligner --override-channels -c conda-forge \
    python=3.11 montreal-forced-aligner=3.4.1 -y
fi
PYTHONNOUSERSITE=1 "$CONDA" run -n hear-aligner python -m pip install \
  seaborn pandas spacy-pkuseg dragonmapper hanziconv
# A pre-existing user-site pandas can make pip falsely report "satisfied"
# without installing it into hear-aligner. Force a local install when strict
# user-site isolation cannot import it.
if ! PYTHONNOUSERSITE=1 "$CONDA" run -n hear-aligner python -c 'import pandas' >/dev/null 2>&1; then
  PYTHONNOUSERSITE=1 "$CONDA" run -n hear-aligner python -m pip install --ignore-installed pandas
fi
PYTHONNOUSERSITE=1 "$CONDA" run -n hear-aligner python -m pip check
for pair in \
  "acoustic english_mfa" \
  "dictionary english_us_mfa" \
  "acoustic mandarin_mfa" \
  "dictionary mandarin_china_mfa"; do
  read -r model_type model_name <<< "$pair"
  "$CONDA" run -n hear-aligner mfa model download "$model_type" "$model_name"
done

if [[ ! -f config.env ]]; then
  cp config.example.env config.env
  echo "[create] config.env"
fi
# shellcheck disable=SC1091
source "$ROOT/config.env"
mkdir -p "$DATASET_ROOT" "$TEXT_ROOT" "$PIPELINE_OUT_DIR" \
  "$EVIDENCE_ROOT" "$OUTPUT_ROOT" "$ROOT/models"

"$CONDA" run -n hear python "$ROOT/scripts/download_assets.py"
bash "$ROOT/scripts/build_praat.sh"

if [[ "$SKIP_MODELS" -eq 0 ]]; then
  echo "[models] Caching Stage-1 public models (this may take a while)"
  "$CONDA" run -n hear-whisper python "$ROOT/scripts/cache_stage1_models.py" whisper
  "$CONDA" run -n hear-sidon python "$ROOT/scripts/cache_stage1_models.py" sidon
  "$CONDA" run -n hear-yamnet python "$ROOT/scripts/cache_stage1_models.py" yamnet
else
  echo "[note] Stage-1 Hub models were skipped and will download on first use."
fi

echo "[OK] Environment installation complete."
echo "Next: place audio under data/audio/<subset>/ and target text under data/target_text/<subset>/."
echo "Then: conda activate hear && python scripts/hear.py check --stage 1"
