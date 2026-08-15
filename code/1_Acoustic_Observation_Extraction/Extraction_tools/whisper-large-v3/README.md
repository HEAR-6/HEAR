# Whisper Large v3 Usage Guide

This directory contains scripts for using [Whisper Large v3](https://huggingface.co/openai/whisper-large-v3), OpenAI's latest state-of-the-art model for automatic speech recognition (ASR).

## Features

- **High accuracy**: 10-20% reduction in errors compared to whisper-large-v2
- **128 Mel frequency bins**: Improved audio representation (vs 80 in previous versions)
- **Cantonese support**: New language token for Cantonese
- **Multilingual**: Supports 99 languages
- **Robust**: Trained on 1M hours of weakly labeled audio + 4M hours of pseudo-labeled audio

## Important Limitations

⚠️ **This model can only handle audio segments up to 30 seconds in length.**

If your audio is longer than 30 seconds, you'll need to split it into chunks.

## Installation

```bash
pip install -r requirements.txt
```

## Model Download (if auto-download is slow)

If automatic model download is too slow, try:

### Method 1: Download script (recommended)

```bash
bash download_model.sh
```

This uses `huggingface-cli` with multi-threading and resume support.

### Method 2: Manual huggingface-cli

```bash
# Install huggingface-cli
pip install huggingface_hub[cli]

# Download model
export HF_ENDPOINT=https://huggingface.co  # or https://hf-mirror.com
huggingface-cli download openai/whisper-large-v3 \
    --local-dir "${HF_HOME:-$HOME/.cache/huggingface}/models/whisper-large-v3" \
    --local-dir-use-symlinks False \
    --resume-download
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
- `--max-duration`: Maximum audio duration in seconds (default: 30)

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

