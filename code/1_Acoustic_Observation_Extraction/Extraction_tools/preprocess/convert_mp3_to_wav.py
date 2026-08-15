#!/usr/bin/env python3
"""
Convert audio files to WAV format.
- If input is already WAV, copy directly to output
- Otherwise, convert to WAV (supports MP3, FLAC, M4A, etc.)
Supports single file or batch conversion of a directory.
Uses multiple methods: ffmpeg (preferred), librosa, or pydub.
"""

import argparse
import os
import sys
import subprocess
import shutil
import time
from pathlib import Path

# Try importing optional libraries
HAS_PYDUB = False
HAS_LIBROSA = False
AudioSegment = None
librosa = None
sf = None


def _ensure_pydub():
    global HAS_PYDUB, AudioSegment
    if AudioSegment is not None:
        return True
    try:
        from pydub import AudioSegment as _AudioSegment
        AudioSegment = _AudioSegment
        HAS_PYDUB = True
        return True
    except ImportError:
        HAS_PYDUB = False
        return False


def _ensure_librosa():
    global HAS_LIBROSA, librosa, sf
    if librosa is not None and sf is not None:
        return True
    try:
        import librosa as _librosa
        import soundfile as _sf
        librosa = _librosa
        sf = _sf
        HAS_LIBROSA = True
        return True
    except ImportError:
        HAS_LIBROSA = False
        return False


def check_ffmpeg():
    """Check if ffmpeg is available."""
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
        return False


def convert_with_ffmpeg(input_path, output_path, sample_rate=16000, channels=1):
    """Convert audio to WAV using ffmpeg command line."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Build ffmpeg command
    cmd = [
        'ffmpeg',
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i', str(input_path),
        '-ar', str(sample_rate),
        '-ac', str(channels),
        '-y',  # Overwrite output file
        str(output_path)
    ]
    
    # Run ffmpeg, suppress output
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")
    
    if not output_path.exists():
        raise RuntimeError(f"Output file was not created: {output_path}")


def convert_with_librosa(input_path, output_path, sample_rate=16000, channels=1):
    if not _ensure_librosa():
        raise RuntimeError("librosa and soundfile are not installed")
    """Convert audio to WAV using librosa and soundfile."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Load audio with librosa
    audio, sr = librosa.load(str(input_path), sr=sample_rate, mono=(channels == 1))
    
    # If stereo is requested but audio is mono, duplicate channel
    if channels == 2 and len(audio.shape) == 1:
        audio = librosa.to_stereo(audio)
    
    # Save with soundfile
    sf.write(str(output_path), audio, sample_rate)


def convert_with_pydub(input_path, output_path, sample_rate=16000, channels=1):
    if not _ensure_pydub():
        raise RuntimeError("pydub is not installed")
    """Convert audio to WAV using pydub."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Load audio file (pydub supports many formats)
    audio = AudioSegment.from_file(str(input_path))
    
    # Set sample rate and channels
    audio = audio.set_frame_rate(sample_rate)
    if channels == 1:
        audio = audio.set_channels(1)
    elif channels == 2:
        audio = audio.set_channels(2)
    
    # Export as WAV
    audio.export(str(output_path), format="wav")


# Supported audio extensions
AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.wma', '.opus'}


def _link_or_copy(src: Path, dst: Path) -> str:
    """
    Fast path for unchanged files:
    1) hard link, 2) symlink, 3) copy.
    Returns the method used.
    """
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except Exception:
        pass
    try:
        os.symlink(src, dst)
        return "symlink"
    except Exception:
        pass
    shutil.copy2(src, dst)
    return "copy"


def convert_audio_to_wav(input_path, output_path=None, sample_rate=16000, channels=1, method=None):
    """
    Convert audio file to WAV format.
    - If input is already WAV, copy directly to output
    - Otherwise, convert to WAV
    
    Args:
        input_path: Path to input audio file
        output_path: Path to output WAV file (if None, auto-generate from input)
        sample_rate: Sample rate for output WAV (default: 16000 Hz)
        channels: Number of channels (1=mono, 2=stereo, default: 1)
        method: Conversion method ('ffmpeg', 'librosa', 'pydub', or None for auto)
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    input_ext = input_path.suffix.lower()
    if input_ext not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {input_ext}. Supported: {AUDIO_EXTENSIONS}")
    
    # Generate output path if not provided
    if output_path is None:
        output_path = input_path.with_suffix('.wav')
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # If input is already WAV, just copy it
    if input_ext == '.wav':
        if input_path != output_path:
            method_used = _link_or_copy(input_path, output_path)
            # Keep per-file logging minimal for large batches.
        else:
            pass
        return output_path
    
    # Otherwise, convert to WAV
    # Determine conversion method
    if method is None:
        # Auto-select method: prefer ffmpeg > librosa > pydub
        if check_ffmpeg():
            method = 'ffmpeg'
        elif _ensure_librosa():
            method = 'librosa'
        elif _ensure_pydub():
            method = 'pydub'
        else:
            raise RuntimeError(
                "No conversion method available. Please install one of:\n"
                "  - ffmpeg (conda install -c conda-forge ffmpeg)\n"
                "  - librosa and soundfile (pip install librosa soundfile)\n"
                "  - pydub (pip install pydub)"
            )
    
    # Perform conversion
    try:
        if method == 'ffmpeg':
            if not check_ffmpeg():
                raise RuntimeError("ffmpeg is not available")
            convert_with_ffmpeg(input_path, output_path, sample_rate, channels)
        elif method == 'librosa':
            convert_with_librosa(input_path, output_path, sample_rate, channels)
        elif method == 'pydub':
            convert_with_pydub(input_path, output_path, sample_rate, channels)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return output_path
    except Exception as e:
        # If method failed and we have alternatives, try them
        if method == 'ffmpeg' and _ensure_librosa():
            try:
                convert_with_librosa(input_path, output_path, sample_rate, channels)
                return output_path
            except Exception as e2:
                pass
        elif method == 'librosa' and _ensure_pydub():
            try:
                convert_with_pydub(input_path, output_path, sample_rate, channels)
                return output_path
            except Exception as e2:
                pass
        
        raise e


# Keep backward compatibility
convert_mp3_to_wav = convert_audio_to_wav


def convert_directory(input_dir, output_dir=None, sample_rate=16000, channels=1, recursive=False, method=None):
    """
    Convert all audio files in a directory to WAV format.
    - WAV files are copied directly
    - Other formats (MP3, FLAC, etc.) are converted to WAV
    
    Args:
        input_dir: Directory containing audio files
        output_dir: Output directory (if None, saves in same directory as input)
        sample_rate: Sample rate for output WAV (default: 16000 Hz)
        channels: Number of channels (1=mono, 2=stereo, default: 1)
        recursive: Whether to search subdirectories recursively
        method: Conversion method ('ffmpeg', 'librosa', 'pydub', or None for auto)
    """
    input_dir = Path(input_dir)
    
    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory not found: {input_dir}")
    
    if output_dir is None:
        output_dir = input_dir
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all audio files in one pass (avoid scanning directory tree multiple times)
    if recursive:
        all_paths = input_dir.rglob("*")
    else:
        all_paths = input_dir.glob("*")
    audio_files = sorted(
        p for p in all_paths if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    skip_items = int(os.environ.get("DATASET_SKIP_ITEMS", "0") or "0")
    max_items = int(os.environ.get("DATASET_MAX_ITEMS", "0") or "0")
    if skip_items > 0:
        audio_files = audio_files[skip_items:]
    if max_items > 0:
        audio_files = audio_files[:max_items]
    if skip_items > 0 or max_items > 0:
        print(
            f"DATASET_SKIP_ITEMS={skip_items}, DATASET_MAX_ITEMS={max_items}: "
            f"processing {len(audio_files)} file(s) (sorted, window applied)"
        )

    if not audio_files:
        print(f"No audio files found in {input_dir}")
        return
    
    print(f"Found {len(audio_files)} audio file(s) to process")
    print("-" * 60)
    
    # Resolve method once for the whole batch to avoid repeated probing per file.
    resolved_method = method
    if resolved_method is None:
        if check_ffmpeg():
            resolved_method = "ffmpeg"
        elif _ensure_librosa():
            resolved_method = "librosa"
        elif _ensure_pydub():
            resolved_method = "pydub"
        else:
            raise RuntimeError(
                "No conversion method available. Please install one of:\n"
                "  - ffmpeg (conda install -c conda-forge ffmpeg)\n"
                "  - librosa and soundfile (pip install librosa soundfile)\n"
                "  - pydub (pip install pydub)"
            )

    # Build temp manifests for this run.
    temp_dir = output_dir / "_temp_convert_mp3_to_wav"
    temp_dir.mkdir(parents=True, exist_ok=True)
    to_convert = []
    to_copy = []
    to_skip_in_place = []
    for p in audio_files:
        if p.suffix.lower() == ".wav":
            if output_dir == input_dir:
                to_skip_in_place.append(p)
            else:
                to_copy.append(p)
        else:
            to_convert.append(p)
    (temp_dir / "to_convert.txt").write_text(
        "\n".join(str(p) for p in to_convert), encoding="utf-8"
    )
    (temp_dir / "to_copy.txt").write_text(
        "\n".join(str(p) for p in to_copy), encoding="utf-8"
    )
    (temp_dir / "to_skip_in_place.txt").write_text(
        "\n".join(str(p) for p in to_skip_in_place), encoding="utf-8"
    )

    converted = 0
    copied = 0
    failed = 0
    processed = 0
    total_actions = len(to_copy) + len(to_convert)
    progress_every = max(100, total_actions // 100) if total_actions else 1
    t_start = time.time()
    
    # Fast path: WAV files that do not need conversion, copy directly.
    for audio_file in to_copy:
        try:
            rel_path = audio_file.relative_to(input_dir)
            output_path = output_dir / rel_path.with_suffix(".wav")
            _link_or_copy(audio_file, output_path)
            copied += 1
        except Exception as e:
            print(f"✗ Failed to copy {audio_file.name}: {e}")
            failed += 1
        finally:
            processed += 1
            if processed % progress_every == 0 or processed == total_actions:
                elapsed = max(time.time() - t_start, 1e-6)
                speed = processed / elapsed
                remain = total_actions - processed
                eta_s = remain / speed if speed > 0 else 0.0
                print(
                    f"[progress] {processed}/{total_actions} "
                    f"({processed / max(1, total_actions) * 100:.1f}%) | "
                    f"{speed:.1f} files/s | ETA {eta_s:.1f}s"
                )

    # Conversion path: non-WAV files.
    for audio_file in to_convert:
        try:
            rel_path = audio_file.relative_to(input_dir)
            output_path = output_dir / rel_path.with_suffix('.wav')
            output_path.parent.mkdir(parents=True, exist_ok=True)
            convert_audio_to_wav(audio_file, output_path, sample_rate, channels, resolved_method)
            converted += 1
        except Exception as e:
            print(f"✗ Failed to process {audio_file.name}: {e}")
            failed += 1
        finally:
            processed += 1
            if processed % progress_every == 0 or processed == total_actions:
                elapsed = max(time.time() - t_start, 1e-6)
                speed = processed / elapsed
                remain = total_actions - processed
                eta_s = remain / speed if speed > 0 else 0.0
                print(
                    f"[progress] {processed}/{total_actions} "
                    f"({processed / max(1, total_actions) * 100:.1f}%) | "
                    f"{speed:.1f} files/s | ETA {eta_s:.1f}s"
                )
    
    print("-" * 60)
    print(f"Processing complete: {converted} converted, {copied} copied, {len(to_skip_in_place)} skipped(in-place), {failed} failed")


def main():
    parser = argparse.ArgumentParser(
        description="Convert audio files to WAV format (WAV files are copied directly)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert a single file
  python convert_mp3_to_wav.py input.mp3
  
  # Convert with custom output path
  python convert_mp3_to_wav.py input.mp3 -o output.wav
  
  # Process all audio files in a directory (WAV copied, others converted)
  python convert_mp3_to_wav.py /path/to/directory -o /path/to/output
  
  # Convert with custom sample rate and channels
  python convert_mp3_to_wav.py input.mp3 --sample-rate 22050 --channels 2
        """
    )
    
    parser.add_argument(
        "input",
        help="Input audio file or directory containing audio files"
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Output WAV file or directory (auto-generated if not specified)"
    )
    
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate for output WAV in Hz (default: 16000)"
    )
    
    parser.add_argument(
        "--channels",
        type=int,
        choices=[1, 2],
        default=1,
        help="Number of channels: 1=mono, 2=stereo (default: 1)"
    )
    
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Recursively search subdirectories (for directory mode)"
    )
    
    parser.add_argument(
        "--method",
        choices=['ffmpeg', 'librosa', 'pydub', 'auto'],
        default='auto',
        help="Conversion method: 'ffmpeg' (preferred), 'librosa', 'pydub', or 'auto' (default: auto)"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    # Convert 'auto' to None
    method = None if args.method == 'auto' else args.method
    
    try:
        if input_path.is_file():
            # Single file conversion
            convert_audio_to_wav(
                input_path,
                args.output,
                args.sample_rate,
                args.channels,
                method
            )
        elif input_path.is_dir():
            # Directory conversion
            convert_directory(
                input_path,
                args.output,
                args.sample_rate,
                args.channels,
                args.recursive,
                method
            )
        else:
            print(f"Error: {input_path} is neither a file nor a directory")
            sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

