# HEAR evaluator

> This is the generic pipeline interface. Its default Stage 2 and inference settings are not the complete ICLR 2027 paper configuration. See the [frozen rules and field exclusions](../reproducibility/README.md) and [experiment coverage](../reproducibility/README.md) for the corresponding settings and reproduction scope.


HEAR is a training-free evaluator for the human-likeness of generated speech.
It extracts acoustic observations, organizes them into rule-based evidence,
then asks an AudioLLM to judge the **raw audio together with that evidence**.

## What is runnable

The implementation has one command-line entry and three stages:

| Command | Output | Implementation |
|---|---|---|
| `python scripts/hear.py stage1` | Raw acoustic-observation JSON | [`run_benchmark_pipeline.py`](1_Acoustic_Observation_Extraction/run_benchmark_pipeline.py) |
| `python scripts/hear.py stage2` | Global/word/segment evidence JSON | [`run_evidence_organization.py`](2_Rule-based_Evidence_Organization/run_evidence_organization.py) |
| `python scripts/hear.py stage3` | Eight dimension scores, overall score, explanation | [`run_transformers.py`](3_AudioLLM_Evaluation_with_Acoustic_Reasoning/run_transformers.py) |
| `python scripts/hear.py evaluate` | All of the above | [`hear.py`](scripts/hear.py) |

Stage 1 implements the paper pipeline: Whisper → MFA → Wavelet for prosody;
Librosa/Praat for acoustic realism; Respiro-en for breathing; YAMNet for
explicit paralinguistic events; and Sidon → ECAPA-TDNN for speaker stability.
Sidon output is consumed only by ECAPA. Stage 3 always receives the original
raw audio, never the Sidon-enhanced audio.

Stage 2 converts ECAPA and Librosa/Praat numeric observations into documented
rule tags. Acoustic/voice-quality summaries are added to `global_tags`, while
ECAPA adjacent-window stability is summarized globally and localized as
`speaker_stability_tag` on overlapping entries in `segment_level`. Stage-2
output has exactly three top-level fields: `global_tags`, `word_level`, and
`segment_level`. See the four-file schema example in [`example/`](example).

## Supported platform

The reproducible installer targets **Linux, Conda, NVIDIA CUDA GPUs, and
internet access during installation**. Stage 3 was exercised with the local
Qwen3-Omni-30B-A3B-Thinking checkpoint on 4 and 8 RTX 5090 GPUs. Other
platforms or AudioLLMs need adaptation and are not claimed as tested paths.

Conda environments are intentionally isolated because TensorFlow/YAMNet, MFA,
and the PyTorch tools have different dependency stacks. The only authoritative
dependency files are under [`environments/`](environments). Upstream snapshots use these shared dependency definitions.

## Install

Prerequisites: Git, Miniconda/Conda, a C++ compiler and `make`, NVIDIA driver,
and enough disk for the public Stage-1 models and your AudioLLM checkpoint.

```bash
git clone https://github.com/HEAR-6/HEAR.git
cd HEAR/code

# Creates 10 named Conda environments, downloads/checks Stage-1 assets,
# builds Praat 6.4.52, and caches Whisper/YAMNet/Sidon models.
bash scripts/setup_envs.sh

conda activate hear
python scripts/hear.py check --stage 1
```

`setup_envs.sh --skip-models` installs packages and the fixed small
checkpoints but skips Hub caches; those models will download when first used.

The installer creates `config.env` automatically. The code/data paths work
without editing because they are resolved relative to that file. To use an
existing AudioLLM checkpoint, edit only:

```bash
export MODEL_PATH="/absolute/path/to/Qwen3-Omni-30B-A3B-Thinking"
```

The repository does not redistribute third-party weights or an 88 MB Praat
binary. [`download_assets.py`](scripts/download_assets.py) installs ECAPA and
Respiro-en with pinned SHA-256 verification; [`build_praat.sh`](scripts/build_praat.sh)
builds the exact Praat 6.4.52 source tag used in the experiments. The full
installer calls both.

## Download the Stage-3 model

The 30B AudioLLM is intentionally not downloaded by the installer. Download it
with the `hf` command from any installed Hub-enabled environment, then set
`MODEL_PATH`:

```bash
conda run -n hear-whisper hf download \
  Qwen/Qwen3-Omni-30B-A3B-Thinking \
  --local-dir code/models/Qwen3-Omni-30B-A3B-Thinking
```

If you are already inside `HEAR/code`, use
`models/Qwen3-Omni-30B-A3B-Thinking` as `--local-dir` instead. Confirm all
Stage-3 paths and GPU imports before evaluation:

```bash
conda activate hear
python scripts/hear.py check --stage 3
```

## Input layout

Create one directory for each evaluation batch. Audio and target text must use
the same batch name and basename:

```text
data/
├── audio/
│   └── my_batch/
│       ├── sample_001.wav
│       └── sample_002.mp3
└── target_text/
    └── my_batch/
        ├── sample_001.txt
        └── sample_002.txt
```

Audio input can be WAV, MP3, FLAC, OGG, M4A, or AAC; Stage 1 standardizes it to
16 kHz mono WAV for extraction. Stage 3 reads the original input audio and a
`.txt` target for every evidence JSON, with exact matching basenames. The bundled
Humanlike-100 sample IDs already equal their audio filename stems
(`1_humanlike100` through `100_humanlike100`); use those same stems for new
target-text files and predictions. The data package does not include target-text
files. Join predictions and human scores directly on these IDs.

## Run the complete evaluator

```bash
conda activate hear
python hear.py my_batch
```

That is the complete public workflow: `my_batch` selects only
`data/audio/my_batch/` and `data/target_text/my_batch/`; completed Stage-1
artifacts are reused automatically. The command validates matching files,
performs strict Stage-1 preflight, runs Stages 1 and 2, checks Stage 3, then
evaluates the raw audio. It stops at the first failed stage.

Intermediate files are isolated by batch:

```text
data/pipeline_runs/my_batch/input_for_model/<sample>.json  # Stage 1
data/evidence/my_batch/<sample>.json                       # Stage 2
data/results/<model>/human_likeness_judging/my_batch/      # Stage 3
data/results/<model>/human_likeness_judging/run_manifest.my_batch.json
```

The advanced `scripts/hear.py` entry remains available for diagnostics and
individual stages. Process-level environment variables override `config.env`,
so an administrator can select available GPUs without editing the file. Useful
controls:

```bash
# Only extract observations and organize evidence (no 30B model required)
python hear.py my_batch --stop-after 2

# Conservative default is one file and one independent tool branch at a time.
python hear.py my_batch --workers 2 --tool-parallelism 2

# Select another set of free GPUs for Stage 3.
CUDA_VISIBLE_DEVICES=4,5,6,7 python scripts/hear.py stage3
```

The first visible GPU is used by the Stage-1 Whisper/Respiro/Sidon/ECAPA
tools. The preflight requires at least 8 GiB free on that GPU; an import-only
CUDA check is not sufficient because a heavily occupied GPU can load Whisper
but fail at its first cuBLAS operation. Select free devices for the complete
run when the configured GPUs are busy:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python hear.py my_batch
```

If a Stage-1 tool fails, dependent tools are skipped, Stage-1 returns a nonzero
status, and evidence JSON is not rebuilt from stale artifacts.

To run or debug a stage separately:

```bash
python scripts/hear.py stage1 -- --skip-existing
python scripts/hear.py stage2
python scripts/hear.py stage3
```

Formal Stage-3 runs use `NUM_RUNS=3`, stochastic seeds recorded in
`run_manifest.json`, and `SMOKE_PREFILL_EMPTY_THINK=0`. Setting the smoke flag
to `1` changes inference behavior; such results are software tests only.

## Verify interfaces without models

The interface example in `code/example/` contains no audio. Its complete
JSON/text interface can be validated with only Python:

```bash
python scripts/validate_example.py
```

Paper result tables and per-item predictions are in
[`evaluation_results/`](../evaluation_results/README.md); local statistics commands
are in [`reproducibility/`](../reproducibility/README.md).
Humanlike-100 audio and human-rating tables are included in the
[data package](../datasets/humanlike100/README.md). The offline aggregation scripts
use its mean scores by default. The
[experiment guide](../reproducibility/README.md) states which runs are covered
and distinguishes this generic pipeline from the exact paper configurations.

## Configuration reference

All paths and experimental inference settings are documented in
[`config.example.env`](config.example.env). `python scripts/hear.py check`
checks every environment; use `--stage 1`, `--stage 2`, or `--stage 3` for a
focused diagnosis. Environment roles and pinned versions are summarized in
[`environments/README.md`](environments/README.md).
