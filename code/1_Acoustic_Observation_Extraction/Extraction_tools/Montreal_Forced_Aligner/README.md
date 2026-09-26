# Montreal Forced Aligner (MFA) Setup Guide

The `mfa_align_from_lab` step in the HEAR pipeline uses [Montreal Forced Aligner (MFA)](https://montreal-forced-aligner.readthedocs.io/) for word- and phone-level forced alignment. Because HEAR supports **Chinese, English, and mixed EN/ZH** scenarios, you must **download English and Chinese acoustic models and pronunciation dictionaries separately**.

## 1. Install MFA

Recommended Conda install (matches the `hear-aligner` environment in `pipeline_tools.json`):

```bash
conda create -n hear-aligner -c conda-forge montreal-forced-aligner=3.4.1 python=3.11 -y
conda activate hear-aligner
```

Verify installation:

```bash
mfa version
mfa model list acoustic    # should be empty initially
mfa model list dictionary  # should be empty initially
```

## 2. Download English Models and Dictionary (Required)

```bash
conda activate hear-aligner

# English acoustic model
mfa model download acoustic english_mfa

# English pronunciation dictionary
mfa model download dictionary english_us_mfa
```

Verify after download:

```bash
mfa model list acoustic
mfa model list dictionary
```

## 3. Download Chinese Models and Dictionary (Required)

Humanlike-100 includes Chinese and mixed EN/ZH utterances; Chinese alignment resources must also be downloaded in advance:

```bash
conda activate hear-aligner

# Chinese (Mandarin) acoustic model
mfa model download acoustic mandarin_mfa

# Chinese (Mainland China) pronunciation dictionary
mfa model download dictionary mandarin_china_mfa
```

Chinese alignment also requires extra Python dependencies ([MFA docs](https://montreal-forced-aligner.readthedocs.io/en/latest/first_steps/alignment_example.html)):

```bash
pip install spacy-pkuseg dragonmapper hanziconv
```

## 4. Model Cache Location

MFA stores downloaded models under the user home directory (typically `~/Documents/MFA` or `~/.local/share/mfa`). Inspect with:

```bash
mfa model inspect acoustic english_mfa
mfa model inspect acoustic mandarin_mfa
```

To set a custom cache path, use the `MFA_ROOT_DATA` environment variable ([MFA docs](https://montreal-forced-aligner.readthedocs.io/en/stable/user_guide/config/global/index.html)).

## 5. Alignment Script

This directory includes `mfa_align_auto_lang.py`: batch alignment that auto-selects EN/ZH MFA resources from Whisper `.lab` transcriptions.

```
Montreal_Forced_Aligner/
├── README.md
└── mfa_align_auto_lang.py
```

## 6. Running in the Pipeline

Stage 1 automatically invokes MFA after Whisper transcription:

```
whisper_transcribe_lab  →  mfa_align_from_lab  →  wavelet
```

From the repository root, render the standalone commands before running:

```bash
cd code/1_Acoustic_Observation_Extraction
python run_benchmark_pipeline.py \
  --dataset-root /path/to/audio \
  --out-dir /path/to/features \
  --only-tools mfa_align_from_lab \
  --dry-run
```

## 7. FAQ

**Q: `mfa model download` fails or is slow?**  
Check network connectivity; try a proxy, or manually download `.zip` files from [MFA Models GitHub Releases](https://github.com/MontrealCorpusTools/mfa-models/releases) and import with `mfa model save`.

**Q: Chinese audio alignment errors?**  
Confirm `mandarin_mfa` and `mandarin_china_mfa` are downloaded and `spacy-pkuseg`, `dragonmapper`, and `hanziconv` are installed.

**Q: English audio alignment errors?**  
Confirm `english_mfa` and `english_us_mfa` are downloaded and Whisper `.lab` text matches the audio language.

**Q: Skip MFA temporarily?**  
MFA is a prerequisite for wavelet prosody analysis. If skipped, wavelet and alignment-dependent tools will not run. Example:

```bash
python run_benchmark_pipeline.py --only-tools resample_to_16k,respiro_breath_detection,sense_of_environment
```

## References

- [MFA pretrained models](https://montreal-forced-aligner.readthedocs.io/en/stable/user_guide/models/index.html)
- [MFA alignment example (EN/ZH)](https://montreal-forced-aligner.readthedocs.io/en/latest/first_steps/alignment_example.html)
- Paper: *HEAR: Human-likeness Evaluation with Acoustic Reasoning for Generative Speech* (ICLR 2027 submission)
