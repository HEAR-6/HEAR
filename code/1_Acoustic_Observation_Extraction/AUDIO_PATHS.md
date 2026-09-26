# Step 1: shared audio paths

The default scheduler now routes tools to shared audio directories instead of staging a WAV copy at every step.

- WAV inputs are read directly: no `convert_mp3_to_wav` directory is created for an all-WAV dataset.
- Mono 16 kHz WAV inputs are shared directly by Whisper, MFA, Wavelet, YAMNet, Respiro, acoustic analysis and Sidon. The resampling stage is skipped.
- When conversion is necessary, the normalized audio is produced in one location and reused by downstream tools. Verified resampling cache entries avoid rewriting on restart.
- MFA's temporary corpus uses links. In the default pipeline, `--no-output-audio` makes MFA publish only alignment artifacts. Wavelet reads the common audio directory and the separate alignment directory.
- Restored audio is a distinct signal. ECAPA uses its restored 16 kHz version rather than incorrectly substituting the original audio.
- Feature JSON reconstruction and coverage checks read the same `audio_paths.json` routing record; they do not require audio files under the feature output directory.

## Usage

```bash
python run_benchmark_pipeline.py \
  --dataset-root /data/corpus/audio \
  --out-dir /results/corpus/features \
  --audio-cache-dir /data/corpus/audio_cache
```

`--audio-cache-dir` is optional and controls where necessary WAV conversion, normalization and restoration outputs are written. Its output tree must be outside the input tree to prevent recursively treating generated files as new source samples.

Use existing prepared audio without copying or recomputing it:

```bash
python run_benchmark_pipeline.py \
  --dataset-root /data/corpus/audio \
  --audio-16k-dir /data/corpus/audio_cache/resample_to_16k \
  --clean-audio-16k-dir /data/corpus/audio_cache/sidon_clean_wav_16k \
  --out-dir /results/corpus/new_features
```

Optional paths:

| Argument | Meaning |
|---|---|
| `--audio-16k-dir` | Existing original-signal mono 16 kHz WAVs; skip conversion and normalization |
| `--clean-audio-dir` | Existing restored WAVs; skip Sidon, normalize only if required |
| `--clean-audio-16k-dir` | Existing restored mono 16 kHz WAVs; skip Sidon and restored-audio normalization |
| `--audio-cache-dir` | Location for transformations that still need to be produced |

Prepared directories must contain exactly the matching relative audio IDs (including nested paths). The scheduler verifies mono/16 kHz where required. The caller is responsible for selecting the prepared signals produced with the intended restoration/preprocessing configuration; matching IDs alone cannot prove provenance. Original and restored audio must not be confused.

Keep shared source files available and treat them as immutable. Reusing a cache directory across unrelated datasets is not supported. Use separate cache directories per dataset and transformation setup. Changing an existing feature directory's recorded routing raises an error; select a new feature output directory instead. Use the existing reconstruction command to read old feature outputs; legacy directories without audio_paths.json retain their original path conventions.

## Validation

Tests cover command routing for all tools, no staging WAVs for normalized input, externally prepared roots, mismatched IDs, stereo validation, actual CPU conversion through the scheduler, restart cache reuse, source preservation, and equality of a real sample's complete feature JSON under the old and new routing.

The CPU integration test also caught and fixed a prior sample-rate-only shortcut: 16 kHz stereo input is now downmixed when mono is requested. Consequently a dataset previously affected by that bug needs a separately versioned extraction; do not mix its old/new features in a frozen experiment.

For the current public entry point, use `run_benchmark_pipeline.py` and `pipeline_tools.json`. Use the configurations in `reproducibility/` and the task guides in `reproducibility/` for the paper settings; the generic scheduler alone is not a complete experiment configuration.
