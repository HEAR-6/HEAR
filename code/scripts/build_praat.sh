#!/usr/bin/env bash
# Build the exact headless Praat version used for the HEAR experiments.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="6.4.52"
EXPECTED_COMMIT="41f8979e92b476d741999b9924746af8e6f094e1"
OUTPUT="${PRAAT_OUTPUT:-${ROOT}/1_Acoustic_Observation_Extraction/Extraction_tools/Librosa_and_praat/praat_barren}"

if [[ -x "$OUTPUT" && "${PRAAT_FORCE_BUILD:-0}" != "1" ]]; then
  INSTALLED_VERSION="$($OUTPUT --version 2>/dev/null || true)"
  if [[ "$INSTALLED_VERSION" == *"Praat ${VERSION}"* ]]; then
    echo "[reuse] $INSTALLED_VERSION at $OUTPUT"
    exit 0
  fi
fi

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "[FAIL] The reproducible praat_barren build is Linux-only." >&2
  echo "       On another OS, install Praat and set PRAAT_EXECUTABLE in config.env." >&2
  exit 1
fi
for command in git make g++; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "[FAIL] Missing build command: $command" >&2
    exit 1
  fi
done

BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hear-praat.XXXXXX")"
cleanup() {
  # BUILD_DIR is created above with a fixed `hear-praat.*` prefix under TMPDIR.
  [[ -n "$BUILD_DIR" && "$BUILD_DIR" == "${TMPDIR:-/tmp}/hear-praat."* ]] && rm -rf -- "$BUILD_DIR"
}
trap cleanup EXIT

echo "[build] Praat ${VERSION} from the official source tag"
git clone --quiet --depth 1 --branch "v${VERSION}" https://github.com/praat/praat.git "$BUILD_DIR/praat"
ACTUAL_COMMIT="$(git -C "$BUILD_DIR/praat" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
  echo "[FAIL] Praat tag resolved to unexpected commit: $ACTUAL_COMMIT" >&2
  exit 1
fi

cd "$BUILD_DIR/praat"
cp makefiles/makefile.defs.linux.barren-gcc.LE makefile.defs
make -j "${PRAAT_BUILD_JOBS:-8}"
BUILT="$BUILD_DIR/praat/praat"
if [[ ! -x "$BUILT" ]]; then
  BUILT="$BUILD_DIR/praat/praat_barren"
fi
if [[ ! -x "$BUILT" ]]; then
  echo "[FAIL] Praat build completed without a praat or praat_barren executable" >&2
  exit 1
fi
mkdir -p "$(dirname "$OUTPUT")"
install -m 0755 "$BUILT" "$OUTPUT"
"$OUTPUT" --version
echo "[OK] installed $OUTPUT"
