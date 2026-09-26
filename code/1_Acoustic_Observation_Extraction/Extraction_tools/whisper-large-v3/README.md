# Whisper Large v3 Usage Guide

This directory contains the [Whisper Large v3](https://huggingface.co/openai/whisper-large-v3) transcription wrapper used in HEAR. Commands below run from this directory.

## Features

- **High accuracy**: 10-20% reduction in errors compared to whisper-large-v2
- **128 Mel frequency bins**: Improved audio representation (vs 80 in previous versions)
- **Cantonese support**: New language token for Cantonese
- **Multilingual**: Supports 99 languages
- **Robust**: Trained on 1M hours of weakly labeled audio + 4M hours of pseudo-labeled audio

## Important Limitations

The model has a 30-second receptive field, while this wrapper supports
long-form decoding and preserves the full waveform by default
(`--max-duration 0`). Setting a positive `--max-duration` explicitly trims
the input and changes the evaluated signal. Humanlike-100 includes recordings
longer than 30 seconds; keep the default for full-utterance transcription.

## Installation

```bash
pip install -r ../../../environments/hear-whisper.txt
```

## Model Download (if auto-download is slow)

If automatic model download is too slow, try:

### Method 1: Download script (recommended)

```bash
bash download_model.sh
```

The download script uses `hf download`, with automatic resume behavior.

### Method 2: Manual download

```bash
# Install the hf CLI
python -m pip install "huggingface_hub[cli]"

# Download model
export HF_ENDPOINT=https://huggingface.co  # or https://hf-mirror.com
hf download openai/whisper-large-v3 \
    --local-dir "${HF_HOME:-$HOME/.cache/huggingface}/models/whisper-large-v3"
```

### Method 3: Switch download endpoint

If the current endpoint is slow:

```bash
# Official source (often faster)
export HF_ENDPOINT=https://huggingface.co
python whisper_large_v3_inference.py --audio your_audio.wav

# Or mirror
export HF_ENDPOINT=https://hf-mirror.com
python whisper_large_v3_inference.py --audio your_audio.wav
```

## Usage

### Basic Usage

```bash
python whisper_large_v3_inference.py --audio path/to/your/audio.wav
```

### Options

- `--audio`: Path to audio file (required)
- `--output`: Path to save transcription text file (optional)
- `--device`: Device to use (`cuda` or `cpu`, default: `cuda`)
- `--max-duration`: Explicit duration cap in seconds; `0` preserves the full waveform (default: `0`).
- `--output-dir`: Per-file transcription directory for batch input.
- `--output-lab-dir`: Cleaned `.lab` transcription directory for MFA.
- `--model-path`: Override the local model directory.

### Examples

```bash
# Transcribe a single file
python whisper_large_v3_inference.py --audio sample.wav

# Save transcription to file
python whisper_large_v3_inference.py --audio sample.wav --output transcription.txt

# Batch transcribe a directory
python whisper_large_v3_inference.py --audio ./data/audio/ --output-dir transcriptions/

# Use CPU instead of GPU
python whisper_large_v3_inference.py --audio sample.wav --device cpu
```

## Example Output

```
What's sort of cool is that you can produce coughs if you have to. 
What do you mean? 
Well, there, I just coughed.
```

## Supported Audio Formats

The script supports any audio format that `torchaudio` can load, including:
- WAV
- MP3
- FLAC
- OGG
- etc.

## Model Details

- **Model**: whisper-large-v3
- **Architecture**: Same as whisper-large-v2, with improvements:
  - 128 Mel frequency bins (vs 80 in previous versions)
  - New Cantonese language token
- **Training**: 1M hours of weakly labeled audio + 4M hours of pseudo-labeled audio
- **Max Duration**: 30 seconds per segment (receptive field)
- **Sample Rate**: 16 kHz (automatically resampled)
- **Performance**: 10-20% reduction in errors compared to large-v2

## Citation

If you use this model, please cite:

```bibtex
@misc{radford2022whisper,
  doi = {10.48550/ARXIV.2212.04356},
  url = {https://arxiv.org/abs/2212.04356},
  author = {Radford, Alec and Kim, Jong Wook and Xu, Tao and Brockman, Greg and McLeavey, Christine and Sutskever, Ilya},
  title = {Robust Speech Recognition via Large-Scale Weak Supervision},
  publisher = {arXiv},
  year = {2022},
  copyright = {arXiv.org perpetual, non-exclusive license}
}
```

## References

- Model page: https://huggingface.co/openai/whisper-large-v3
- Paper: https://arxiv.org/abs/2212.04356
