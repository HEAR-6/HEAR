#!/usr/bin/env bash
# HEAR pipeline entry: Sidon speech restoration on a directory of WAV files.
# Usage: bash scripts/sidon_clean_pipeline.sh <input_dir> <output_dir> [temp_dir]
set -euo pipefail

INPUT_DIR="${1:?missing input_dir}"
OUTPUT_DIR="${2:?missing output_dir}"
TEMP_DIR="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${OUTPUT_DIR}"
if [[ -n "${TEMP_DIR}" ]]; then
  mkdir -p "${TEMP_DIR}"
fi

python "${SCRIPT_DIR}/sidon_restore_dir.py" \
  "${INPUT_DIR}" \
  "${OUTPUT_DIR}" \
  ${TEMP_DIR:+--temp-dir "${TEMP_DIR}"} \
  --skip-existing
