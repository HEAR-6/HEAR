#!/usr/bin/env python3
"""
Whisper Large v3 Inference Script
Based on: https://huggingface.co/openai/whisper-large-v3

Whisper large-v3 is OpenAI's latest state-of-the-art model for automatic speech recognition (ASR).
Key improvements over large-v2:
- Uses 128 Mel frequency bins instead of 80
- New language token for Cantonese
- 10-20% reduction in errors compared to large-v2
- Trained on 1M hours of weakly labeled audio + 4M hours of pseudo-labeled audio

Note: The model has a 30-second receptive field. For longer audio, use chunked or sequential processing.
"""


import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer
from huggingface_hub import hf_hub_download
import argparse
from typing import List, Optional
from pathlib import Path
import glob
import os
import shutil
import json
import sys
from tqdm import tqdm
import time

# Cache base path (override with HF_HOME or HUGGINGFACE_HUB_CACHE)
CACHE_BASE_PATH = Path(
    os.environ.get(
        "HF_HOME",
        os.environ.get("HUGGINGFACE_HUB_CACHE", str(Path.home() / ".cache" / "huggingface")),
    )
)
# Default local model path.  WHISPER_MODEL_PATH makes the checkpoint location
# explicit on shared servers where the model cache and Conda environments live
# on different filesystems.
DEFAULT_LOCAL_MODEL_PATH = Path(
    os.environ.get(
        "WHISPER_MODEL_PATH",
        str(CACHE_BASE_PATH / "models" / "whisper-large-v3"),
    )
).expanduser()

# HuggingFace endpoint (defaults to official hub if HF_ENDPOINT is unset)
# Common endpoints:
# - https://huggingface.co (official, often faster)
# - https://hf-mirror.com (mirror; try if official is slow)
# Override with the HF_ENDPOINT environment variable.
# Tip: if download is slow, switch endpoint or use download_model.sh
HF_ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://huggingface.co')
# Set at import time so subsequent downloads use the chosen endpoint
if 'HF_ENDPOINT' not in os.environ:
    os.environ['HF_ENDPOINT'] = HF_ENDPOINT


def load_model(device='cuda', dtype=None, model_path=None):
    """
    Load Whisper Large v3 model and processor
    
    Model Details:
    - Model: openai/whisper-large-v3
    - Processor/Tokenizer: openai/whisper-large-v3
    
    Args:
        device: Device to run on ('cuda' or 'cpu')
        dtype: Data type for model weights (torch.float16 or torch.float32)
        model_path: Local path to model directory (if None, uses DEFAULT_LOCAL_MODEL_PATH)
    
    Returns:
        model, processor, tokenizer
    """
    # Pick safe dtype by device: CPU -> fp32, CUDA -> fp16.
    if dtype is None:
        dtype = torch.float16 if (device == 'cuda' and torch.cuda.is_available()) else torch.float32

    # Resolve model path: argument first, then default
    if model_path is None:
        model_path = DEFAULT_LOCAL_MODEL_PATH
    else:
        model_path = Path(model_path).expanduser().resolve()
    
    # Check whether a local checkpoint exists
    if model_path.exists() and ((model_path / 'pytorch_model.bin').exists() or (model_path / 'model.safetensors').exists()):
        print(f"Loading Whisper Large v3 model from local path: {model_path}")
        try:
            model = WhisperForConditionalGeneration.from_pretrained(
                str(model_path),
                dtype=dtype,
                local_files_only=True,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            print("✅ Model loaded successfully from local path")
        except Exception as e:
            print(f"⚠️  Failed to load from local path: {e}")
            print("Falling back to HuggingFace download...")
            print(f"Using Hugging Face endpoint: {HF_ENDPOINT}")
            # Set HF_ENDPOINT environment variable for this download
            os.environ['HF_ENDPOINT'] = HF_ENDPOINT
            
            # Try downloading with retry mechanism
            max_retries = 3
            retry_delay = 5  # seconds
            for attempt in range(max_retries):
                try:
                    print(f"Download attempt {attempt + 1}/{max_retries}...")
                    model = WhisperForConditionalGeneration.from_pretrained(
                        'openai/whisper-large-v3', 
                        dtype=dtype,
                        low_cpu_mem_usage=True,
                        use_safetensors=True,
                        cache_dir=str(CACHE_BASE_PATH),
                    )
                    break  # Success, exit retry loop
                except Exception as e2:
                    if attempt < max_retries - 1:
                        print(f"⚠️  Download failed: {e2}")
                        print(f"Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                    else:
                        print(f"❌ Failed to download after {max_retries} attempts")
                        print(f"Error: {e2}")
                        raise
    else:
        print(f"Local model not found at: {model_path}")
        print("Downloading from HuggingFace...")
        print(f"Using Hugging Face endpoint: {HF_ENDPOINT}")
        # Set HF_ENDPOINT environment variable for this download
        os.environ['HF_ENDPOINT'] = HF_ENDPOINT
        
        # Try downloading with retry mechanism
        max_retries = 3
        retry_delay = 5  # seconds
        for attempt in range(max_retries):
            try:
                print(f"Download attempt {attempt + 1}/{max_retries}...")
                model = WhisperForConditionalGeneration.from_pretrained(
                    'openai/whisper-large-v3', 
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                    use_safetensors=True,
                    cache_dir=str(CACHE_BASE_PATH),
                )
                break  # Success, exit retry loop
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"⚠️  Download failed: {e}")
                    print(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    print(f"❌ Failed to download after {max_retries} attempts")
                    print(f"Error: {e}")
                    print("\n💡 Suggestions:")
                    print("1. Check your network connection")
                    print("2. Try setting HF_ENDPOINT to a different mirror:")
                    print("   export HF_ENDPOINT=https://huggingface.co")
                    print("3. Or manually download the model and place it at:")
                    print(f"   {DEFAULT_LOCAL_MODEL_PATH}")
                    raise
    
    if device == 'cuda' and torch.cuda.is_available():
        model = model.cuda()
        print(f"Model loaded on CUDA: {torch.cuda.get_device_name(0)}")
    else:
        model = model.cpu()
        print("Model loaded on CPU")
    
    print("Loading processor and tokenizer...")
    # Try to load processor/tokenizer from the same directory as the model first
    # This is the most reliable way since model and processor/tokenizer are downloaded together
    local_processor_path = None
    
    # Priority 1: Check if processor files exist in the model directory
    if model_path.exists() and (model_path / 'preprocessor_config.json').exists():
        local_processor_path = str(model_path)
        print(f"Found processor/tokenizer in model directory: {local_processor_path}")
    else:
        # Priority 2: Check hub cache directory
        cache_dir = CACHE_BASE_PATH / 'hub'
        whisper_cache = cache_dir / 'models--openai--whisper-large-v3' / 'snapshots'
        if whisper_cache.exists():
            snapshots = list(whisper_cache.glob('*'))
            if snapshots and snapshots[0].is_dir():
                snapshot_path = snapshots[0]
                if (snapshot_path / 'preprocessor_config.json').exists():
                    local_processor_path = str(snapshot_path)
                    print(f"Found processor/tokenizer in hub cache: {local_processor_path}")
    
    try:
        if local_processor_path:
            # Load from local path directly
            processor = WhisperProcessor.from_pretrained(local_processor_path, local_files_only=True)
            tokenizer = WhisperTokenizer.from_pretrained(local_processor_path, local_files_only=True)
            print("✅ Processor and tokenizer loaded from local path")
        else:
            # Try loading by model name with local_files_only
            processor = WhisperProcessor.from_pretrained('openai/whisper-large-v3', local_files_only=True, cache_dir=str(CACHE_BASE_PATH))
            tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-large-v3', local_files_only=True, cache_dir=str(CACHE_BASE_PATH))
            print("✅ Processor and tokenizer loaded from local cache")
    except Exception as e:
        print(f"⚠️  Failed to load from local cache: {e}")
        print("Attempting to load from HuggingFace (requires network)...")
        print(f"Using Hugging Face endpoint: {HF_ENDPOINT}")
        # Set HF_ENDPOINT environment variable for this download
        os.environ['HF_ENDPOINT'] = HF_ENDPOINT
        
        # Try downloading with retry mechanism
        max_retries = 3
        retry_delay = 5  # seconds
        force_download = False
        
        for attempt in range(max_retries):
            try:
                print(f"Download attempt {attempt + 1}/{max_retries}...")
                if force_download:
                    print("Force re-downloading corrupted files...")
                
                # Fallback to online loading if local fails
                download_kwargs = {
                    'cache_dir': str(CACHE_BASE_PATH),
                }
                
                # Hugging Face Hub resumes downloads by default.  The removed
                # resume_download argument is incompatible with Transformers 5.
                if force_download:
                    download_kwargs['force_download'] = True
                
                processor = WhisperProcessor.from_pretrained('openai/whisper-large-v3', **download_kwargs)
                tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-large-v3', **download_kwargs)
                break  # Success, exit retry loop
            except Exception as e2:
                error_str = str(e2).lower()
                # Check if error is due to file corruption/size mismatch
                if 'consistency check failed' in error_str or 'size' in error_str:
                    print(f"⚠️  File corruption detected: {e2}")
                    if attempt < max_retries - 1:
                        print("Will force re-download on next attempt...")
                        force_download = True  # Force download on next retry
                        print(f"Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                    else:
                        print(f"❌ Failed to download after {max_retries} attempts")
                        print(f"Error: {e2}")
                        raise
                elif attempt < max_retries - 1:
                    print(f"⚠️  Download failed: {e2}")
                    print(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    print(f"❌ Failed to download after {max_retries} attempts")
                    print(f"Error: {e2}")
                    raise
    
    # Fix attention mask warning: ensure pad_token and eos_token are different
    # For Whisper models, typically use unk_token as pad_token
    if tokenizer.pad_token is None or (hasattr(tokenizer, 'eos_token') and tokenizer.pad_token == tokenizer.eos_token):
        if tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        elif hasattr(tokenizer, 'eos_token') and tokenizer.eos_token is not None:
            # Fallback: use eos_token_id but set pad_token_id differently
            # This is a workaround - ideally we'd add a new token, but for Whisper this is usually fine
            tokenizer.pad_token_id = tokenizer.eos_token_id
            # Note: This may still trigger the warning, but it's the best we can do without modifying the model
    
    # Fix LogitsProcessor warning: explicitly set generation config to avoid duplicate processors
    # Clear any existing begin_suppress_tokens to avoid conflicts
    if hasattr(model.generation_config, 'begin_suppress_tokens'):
        model.generation_config.begin_suppress_tokens = None
    
    return model, processor, tokenizer


def preprocess_audio(audio_path, max_duration=0, target_sr=16000):
    """
    Preprocess audio file for Whisper Large v3
    
    Args:
        audio_path: Path to audio file
        max_duration: Explicit duration cap; 0 (default) preserves the whole waveform.
        target_sr: Target sample rate (16000 Hz for Whisper)
    
    Returns:
        Preprocessed audio tensor
    """
    print(f"Loading audio from: {audio_path}")
    # Try to load with torchaudio, using soundfile backend to avoid torchcodec dependency
    # We prioritize soundfile backend and direct soundfile library to avoid torchcodec issues
    audio = None
    sr = None
    
    # Method 1: Try torchaudio with soundfile backend
    try:
        audio, sr = torchaudio.load(audio_path, backend="soundfile")
    except Exception as e1:
        # Method 2: Try direct soundfile library (most reliable, no torchcodec dependency)
        try:
            import soundfile as sf
            data, sr = sf.read(audio_path)
            audio = torch.from_numpy(data).float()
            if audio.dim() == 1:
                audio = audio.unsqueeze(0)
            else:
                # soundfile returns (samples, channels), convert to (channels, samples)
                audio = audio.transpose(0, 1)
        except Exception as e2:
            # Method 3: Try sox_io backend
            try:
                audio, sr = torchaudio.load(audio_path, backend="sox_io")
            except Exception as e3:
                # Method 4: Last resort - try default (may fail with torchcodec)
                try:
                    audio, sr = torchaudio.load(audio_path)
                except Exception as e4:
                    raise RuntimeError(
                        f"Failed to load audio file: {audio_path}\n"
                        f"Tried methods:\n"
                        f"  1. torchaudio with soundfile backend: {e1}\n"
                        f"  2. soundfile library directly: {e2}\n"
                        f"  3. torchaudio with sox_io backend: {e3}\n"
                        f"  4. torchaudio default: {e4}\n"
                        f"Please ensure soundfile is installed: pip install soundfile"
                    )
    
    # Convert to mono if stereo
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    
    # Resample to target sample rate
    if sr != target_sr:
        print(f"Resampling from {sr} Hz to {target_sr} Hz")
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        audio = resampler(audio)
    
    # Long inputs are processed by Whisper's sequential timestamp decoding below.
    # A crop is performed only when explicitly requested by the caller.
    max_samples = int(target_sr * max_duration)
    if max_duration > 0 and audio.shape[1] > max_samples:
        print(f"Warning: Audio is longer than {max_duration} seconds. Trimming to {max_duration} seconds.")
        audio = audio[:, :max_samples]
    else:
        actual_duration = audio.shape[1] / target_sr
        print(f"Audio duration: {actual_duration:.2f} seconds")
    
    return audio[0]  # Return single channel


def transcribe_audio(model, processor, tokenizer, audio, device='cuda'):
    """
    Transcribe audio using Whisper Large v3
    
    Args:
        model: Whisper Large v3 model
        processor: WhisperProcessor
        tokenizer: WhisperTokenizer
        audio: Preprocessed audio tensor
        device: Device to run on
    
    Returns:
        Transcribed text
    """
    # Follow README example: processor without language/task specification
    long_form = len(audio) > 30 * 16000
    inputs = processor(audio, return_tensors="pt", sampling_rate=16000,
                       truncation=False if long_form else True,
                       padding='longest' if long_form else 'max_length',
                       return_attention_mask=True)
    
    model_dtype = next(model.parameters()).dtype
    if device == 'cuda' and torch.cuda.is_available():
        input_features = inputs['input_features'].cuda().to(model_dtype)
        # Always create attention_mask if not present to avoid warnings
        if 'attention_mask' in inputs:
            attention_mask = inputs['attention_mask'].cuda()
        else:
            # Create attention mask: all ones since we have a single audio input
            attention_mask = torch.ones(input_features.shape[:2], dtype=torch.long, device=input_features.device)
    else:
        input_features = inputs['input_features'].to(model_dtype)
        if 'attention_mask' in inputs:
            attention_mask = inputs['attention_mask']
        else:
            attention_mask = torch.ones(input_features.shape[:2], dtype=torch.long)
    
    # Generate transcription
    # Explicitly pass attention_mask to avoid warnings
    generation_kwargs = {'return_timestamps': True} if long_form else {}
    with torch.no_grad():
        model_out = model.generate(
            input_features,
            attention_mask=attention_mask,
            **generation_kwargs,
        )
    
    text = tokenizer.decode(model_out[0], skip_special_tokens=True)
    return text


def clean_transcription_for_lab(text: str) -> str:
    """
    Clean transcription text for MFA .lab file format.
    - Remove speaker tags [S1], [S2], etc.
    - Remove paralinguistic markers (coughs), (laughs), etc.
    - Keep main lexical content
    """
    import re
    # Remove speaker tags [S1], [S2], etc.
    text = re.sub(r'\[S\d+\]\s*', '', text)
    # Remove paralinguistic markers (coughs), (laughs), etc.
    text = re.sub(r'\([^)]+\)', '', text)
    # Collapse extra whitespace
    text = ' '.join(text.split())
    return text.strip()


def find_wav_files(directory):
    """
    Find all WAV files in a directory (recursively)
    
    Args:
        directory: Path to directory
    
    Returns:
        List of WAV file paths
    """
    directory = Path(directory)
    wav_files = []
    
    # Find all .wav files recursively
    for pattern in ['**/*.wav', '**/*.WAV']:
        wav_files.extend(directory.glob(pattern))
    
    # Sort for consistent processing order
    wav_files = sorted(wav_files)
    return wav_files


def _expected_lab_path_for_wav(wav_file: Path, audio_root: Path, lab_dir: Path) -> Path:
    """Match batch output layout: preserve relative path under lab_dir when possible."""
    try:
        rel_path = wav_file.relative_to(audio_root)
        return lab_dir / rel_path.with_suffix(".lab")
    except ValueError:
        return lab_dir / f"{wav_file.stem}.lab"


def main():
    parser = argparse.ArgumentParser(
        description='Transcribe audio using Whisper Large v3',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transcribe a single audio file (uses local model if available)
  python whisper_large_v3_inference.py --audio path/to/audio.wav
  
  # Transcribe all WAV files in a folder
  python whisper_large_v3_inference.py --audio path/to/folder --output transcriptions.txt
  
  # Transcribe folder with individual output files
  python whisper_large_v3_inference.py --audio path/to/folder --output-dir transcriptions/
  
  # Transcribe with CPU (if CUDA not available)
  python whisper_large_v3_inference.py --audio path/to/audio.wav --device cpu
  
  # Use custom model path
  python whisper_large_v3_inference.py --audio path/to/audio.wav --model-path /path/to/model
        """
    )
    
    parser.add_argument(
        '--audio',
        type=str,
        required=True,
        help='Path to audio file or directory containing WAV files'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save transcription (for single file) or combined output (for folder)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Directory to save individual transcription files (one per audio file)'
    )
    
    parser.add_argument(
        '--output-lab-dir',
        type=str,
        default=None,
        help='Directory to save .lab files (cleaned transcription for MFA alignment)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run on (default: cuda)'
    )
    
    parser.add_argument(
        '--max-duration',
        type=int,
        default=0,
        help='Explicit audio duration cap; 0 preserves full audio with long-form decoding (default: 0)'
    )
    
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help=f'Local path to model directory (default: {DEFAULT_LOCAL_MODEL_PATH})'
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Skip WAV files whose .lab already exists under --output-lab-dir (resume friendly)',
    )

    args = parser.parse_args()

    # Check if audio file/directory exists
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: Audio file or directory not found: {args.audio}")
        return

    # Resume: skip files that already have .lab (before loading the model when possible)
    lab_dir_for_skip: Optional[Path] = Path(args.output_lab_dir) if args.output_lab_dir else None

    if audio_path.is_file() and args.skip_existing and lab_dir_for_skip is not None:
        lab_dir_for_skip.mkdir(parents=True, exist_ok=True)
        expected = lab_dir_for_skip / f"{audio_path.stem}.lab"
        if expected.exists():
            print(f"Skip-existing: {expected.name} already present, skipping.")
            return 0

    pending_wav_files: Optional[List[Path]] = None
    if audio_path.is_dir():
        wav_files = find_wav_files(audio_path)
        skip_items = int(os.environ.get("DATASET_SKIP_ITEMS", "0") or "0")
        max_items = int(os.environ.get("DATASET_MAX_ITEMS", "0") or "0")
        if skip_items > 0:
            wav_files = wav_files[skip_items:]
        if max_items > 0:
            wav_files = wav_files[:max_items]
        if skip_items > 0 or max_items > 0:
            print(
                f"DATASET_SKIP_ITEMS={skip_items}, DATASET_MAX_ITEMS={max_items}: "
                f"{len(wav_files)} WAV file(s) in queue (sorted, window applied)"
            )
        if not wav_files:
            print(f"Error: No WAV files found in directory: {args.audio}")
            return
        if args.skip_existing and lab_dir_for_skip is not None:
            lab_dir_for_skip.mkdir(parents=True, exist_ok=True)
            pending_wav_files = [
                w for w in wav_files
                if not _expected_lab_path_for_wav(w, audio_path, lab_dir_for_skip).exists()
            ]
            n_done = len(wav_files) - len(pending_wav_files)
            if n_done:
                print(f"Skip-existing: {n_done} file(s) already have .lab under {lab_dir_for_skip}")
            if not pending_wav_files:
                print("All WAV files already have .lab; nothing to do.")
                return 0
        else:
            pending_wav_files = wav_files

    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU")
        args.device = 'cpu'

    # Load model (will use local path if available)
    model, processor, tokenizer = load_model(device=args.device, model_path=args.model_path)

    # Determine if input is a file or directory
    if audio_path.is_file():
        # Single file processing
        print(f"\nProcessing single file: {audio_path}")
        audio = preprocess_audio(str(audio_path), max_duration=args.max_duration)
        transcription = transcribe_audio(model, processor, tokenizer, audio, device=args.device)
        
        # Print results
        print("\n" + "="*60)
        print("TRANSCRIPTION RESULT:")
        print("="*60)
        print(transcription)
        print("="*60 + "\n")
        
        # Save to file if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(transcription)
            print(f"Transcription saved to: {output_path}")
        
        # Save .lab file if requested
        if args.output_lab_dir:
            lab_dir = Path(args.output_lab_dir)
            lab_dir.mkdir(parents=True, exist_ok=True)
            lab_path = lab_dir / f"{audio_path.stem}.lab"
            cleaned_text = clean_transcription_for_lab(transcription)
            with open(lab_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)
            print(f"Lab file saved to: {lab_path}")
    
    elif audio_path.is_dir():
        # Batch processing (list may already exclude existing .lab when --skip-existing)
        assert pending_wav_files is not None
        wav_files = pending_wav_files

        print(f"\nFound {len(wav_files)} WAV file(s) to process")
        print("="*60)
        
        results = []
        output_dir = None
        if args.output_dir:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Individual transcriptions will be saved to: {output_dir}")
        
        lab_dir = None
        if args.output_lab_dir:
            lab_dir = Path(args.output_lab_dir)
            lab_dir.mkdir(parents=True, exist_ok=True)
            print(f"Lab files will be saved to: {lab_dir}")
        
        # Process each file
        failed_items = []
        for wav_file in tqdm(wav_files, desc="Processing files"):
            try:
                print(f"\nProcessing: {wav_file.name}")
                audio = preprocess_audio(str(wav_file), max_duration=args.max_duration)
                transcription = transcribe_audio(model, processor, tokenizer, audio, device=args.device)
                
                # Save individual file if output_dir is specified
                if output_dir:
                    output_file = output_dir / f"{wav_file.stem}.txt"
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(transcription)
                    print(f"  Saved to: {output_file}")
                
                # Save .lab file if lab_dir is specified
                if lab_dir:
                    # Preserve relative path structure from input directory
                    try:
                        rel_path = wav_file.relative_to(audio_path)
                        # Create output path maintaining directory structure
                        lab_file = lab_dir / rel_path.with_suffix('.lab')
                        lab_file.parent.mkdir(parents=True, exist_ok=True)
                    except ValueError:
                        # If relative path calculation fails, use filename only
                        lab_file = lab_dir / f"{wav_file.stem}.lab"
                    
                    cleaned_text = clean_transcription_for_lab(transcription)
                    with open(lab_file, 'w', encoding='utf-8') as f:
                        f.write(cleaned_text)
                    print(f"  Lab file saved to: {lab_file}")
                
                # Store result for combined output
                results.append({
                    'file': wav_file.name,
                    'path': str(wav_file),
                    'transcription': transcription
                })
                
            except Exception as e:
                print(f"  Error processing {wav_file.name}: {e}", file=sys.stderr)
                failed_items.append({"file": wav_file.name, "path": str(wav_file), "error": str(e)})
                results.append({
                    'file': wav_file.name,
                    'path': str(wav_file),
                    'transcription': f"[ERROR: {str(e)}]"
                })
        
        # Save combined output if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                for result in results:
                    f.write(f"File: {result['file']}\n")
                    f.write(f"Path: {result['path']}\n")
                    f.write(f"Transcription: {result['transcription']}\n")
                    f.write("-" * 60 + "\n\n")
            print(f"\nCombined transcription saved to: {output_path}")
        
        # Print summary
        print("\n" + "="*60)
        print(f"Processing complete! Processed {len(results)} file(s)")
        print("="*60)

        # Strict output check for pipeline mode:
        # If lab output is requested but no .lab was generated, fail explicitly.
        if lab_dir is not None:
            generated_labs = list(lab_dir.rglob("*.lab"))
            if len(generated_labs) == 0:
                err_payload = {
                    "error": "no_lab_generated",
                    "audio_input": str(audio_path),
                    "output_lab_dir": str(lab_dir),
                    "total_files": len(wav_files),
                    "failed_items": failed_items,
                }
                try:
                    (lab_dir / "_errors.json").write_text(
                        json.dumps(err_payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                print(f"ERROR: No .lab files were generated under {lab_dir}", file=sys.stderr)
                return 2

        # If any file failed, return non-zero so caller can surface failure.
        if failed_items:
            if lab_dir is not None:
                try:
                    (lab_dir / "_errors.json").write_text(
                        json.dumps(
                            {
                                "error": "partial_or_full_failures",
                                "audio_input": str(audio_path),
                                "output_lab_dir": str(lab_dir),
                                "total_files": len(wav_files),
                                "failed_items": failed_items,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            print(f"ERROR: {len(failed_items)} file(s) failed during transcription", file=sys.stderr)
            return 3

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
