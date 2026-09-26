#!/usr/bin/env python3
"""
Resample audio files to 16kHz sample rate.
Supports various audio formats: wav, mp3, flac, m4a, etc.
Uses multiple methods: ffmpeg (preferred), librosa, or pydub.
"""

import argparse
import os
import sys
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import wave
from functools import lru_cache

@lru_cache(maxsize=1)
def _resample_backend_signature():
    from importlib.metadata import version, PackageNotFoundError
    result = {}
    for name in ['librosa', 'soundfile', 'pydub']:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    try:
        result['ffmpeg'] = subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        result['ffmpeg'] = None
    return result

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
    import shutil
    shutil.copy2(src, dst)
    return "copy"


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


def get_audio_info_ffmpeg(input_path):
    """Get audio sample rate using ffmpeg."""
    try:
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'a:0',
            '-show_entries', 'stream=sample_rate',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            str(input_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return int(float(result.stdout.strip()))
    except Exception:
        pass
    return None


def get_sample_rate_fast(input_path):
    """Get sample rate quickly; prefer stdlib for wav, fallback to ffprobe."""
    input_path = Path(input_path)
    if input_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(input_path), "rb") as wf:
                return int(wf.getframerate())
        except Exception:
            pass
    return get_audio_info_ffmpeg(input_path)


def _matches_audio_format(path, sample_rate, channels):
    try:
        with wave.open(str(path), 'rb') as f:
            return f.getframerate() == sample_rate and f.getnchannels() == channels
    except (wave.Error, EOFError):
        import json
        try:
            data = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
                '-show_entries', 'stream=sample_rate,channels', '-of', 'json', str(path)], text=True)
            stream = json.loads(data)['streams'][0]
            return int(stream['sample_rate']) == sample_rate and int(stream['channels']) == channels
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
            return False


def resample_with_ffmpeg(
    input_path,
    output_path,
    sample_rate=16000,
    channels=1,
    skip_sr_check=False,
    ffmpeg_threads=1,
):
    """Resample audio to target sample rate using ffmpeg."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Optional sample-rate check (can be skipped when prefiltered in batch mode).
    if not skip_sr_check:
        if _matches_audio_format(input_path, sample_rate, channels):
            # Copy file if different path
            if input_path != output_path:
                _link_or_copy(input_path, output_path)
            return
    
    # Build ffmpeg command
    cmd = [
        'ffmpeg',
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-threads',
        str(ffmpeg_threads),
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


def resample_with_librosa(input_path, output_path, sample_rate=16000, channels=1):
    if not _ensure_librosa():
        raise RuntimeError("librosa and soundfile are not installed")
    """Resample audio using librosa and soundfile."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Get current sample rate
    try:
        info = sf.info(str(input_path))
        current_sr = info.samplerate
        if current_sr == sample_rate and info.channels == channels:
            print(f"  Sample rate already {sample_rate} Hz, skipping...")
            if input_path != output_path:
                _link_or_copy(input_path, output_path)
            return
    except Exception:
        pass
    
    # Load audio with librosa (automatically resamples)
    audio, sr = librosa.load(str(input_path), sr=sample_rate, mono=(channels == 1))
    
    # If stereo is requested but audio is mono, duplicate channel
    if channels == 2 and len(audio.shape) == 1:
        audio = librosa.to_stereo(audio)
    
    # Save with soundfile
    sf.write(str(output_path), audio, sample_rate)


def resample_with_pydub(input_path, output_path, sample_rate=16000, channels=1):
    if not _ensure_pydub():
        raise RuntimeError("pydub is not installed")
    """Resample audio using pydub."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Load audio file
    audio = AudioSegment.from_file(str(input_path))
    
    # Get current sample rate
    current_sr = audio.frame_rate
    if current_sr == sample_rate and audio.channels == channels:
        print(f"  Sample rate already {sample_rate} Hz, skipping...")
        if input_path != output_path:
            _link_or_copy(input_path, output_path)
        return
    
    # Set sample rate and channels
    audio = audio.set_frame_rate(sample_rate)
    if channels == 1:
        audio = audio.set_channels(1)
    elif channels == 2:
        audio = audio.set_channels(2)
    
    # Export as WAV
    audio.export(str(output_path), format="wav")


def _resample_audio_uncached(
    input_path,
    output_path=None,
    sample_rate=16000,
    channels=1,
    method=None,
    prechecked_need_resample=False,
    ffmpeg_threads=1,
):
    """
    Resample audio file to target sample rate.
    
    Args:
        input_path: Path to input audio file
        output_path: Path to output audio file (if None, overwrites input)
        sample_rate: Target sample rate (default: 16000 Hz)
        channels: Number of channels (1=mono, 2=stereo, default: 1)
        method: Conversion method ('ffmpeg', 'librosa', 'pydub', or None for auto)
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    if input_path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {input_path.suffix}")
    
    # Generate output path if not provided
    if output_path is None:
        output_path = input_path
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    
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
    
    # Perform resampling
    try:
        if method == 'ffmpeg':
            resample_with_ffmpeg(
                input_path,
                output_path,
                sample_rate,
                channels,
                skip_sr_check=prechecked_need_resample,
                ffmpeg_threads=ffmpeg_threads,
            )
        elif method == 'librosa':
            resample_with_librosa(input_path, output_path, sample_rate, channels)
        elif method == 'pydub':
            resample_with_pydub(input_path, output_path, sample_rate, channels)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return output_path
    except Exception as e:
        # If method failed and we have alternatives, try them
        if method == 'ffmpeg' and _ensure_librosa():
            try:
                resample_with_librosa(input_path, output_path, sample_rate, channels)
                return output_path
            except Exception as e2:
                pass
        elif method == 'librosa' and _ensure_pydub():
            try:
                resample_with_pydub(input_path, output_path, sample_rate, channels)
                return output_path
            except Exception as e2:
                pass
        
        raise e


def resample_audio(input_path, output_path=None, sample_rate=16000, channels=1,
                   method=None, prechecked_need_resample=False, ffmpeg_threads=1):
    """Reuse a verified conversion; never overwrite a shared audio target in place."""
    import hashlib
    import json
    import tempfile
    src = Path(input_path)
    if output_path is None or Path(output_path).absolute() == src.absolute():
        return _resample_audio_uncached(src, output_path, sample_rate, channels,
                                        method, prechecked_need_resample, ffmpeg_threads)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    def digest(p):
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda: f.read(1024 * 1024), b''):
                h.update(b)
        return h.hexdigest()
    key = dict(input_sha256=digest(src), sample_rate=sample_rate, channels=channels,
               method=method, prechecked_need_resample=prechecked_need_resample,
               ffmpeg_threads=ffmpeg_threads, implementation_sha256=digest(Path(__file__)),
               backends=_resample_backend_signature())
    meta = dst.with_suffix(dst.suffix + '.resample.json')
    if dst.exists() and meta.exists():
        try:
            cached = json.loads(meta.read_text())
            if cached['key'] == key and cached['output_sha256'] == digest(dst):
                return dst
        except (ValueError, KeyError, OSError):
            pass
    fd, name = tempfile.mkstemp(prefix='.' + dst.stem + '.', suffix=dst.suffix, dir=dst.parent)
    os.close(fd)
    temp = Path(name)
    try:
        _resample_audio_uncached(src, temp, sample_rate, channels, method,
                                 prechecked_need_resample, ffmpeg_threads)
        record = dict(key=key, output_sha256=digest(temp))
        if digest(src) != key['input_sha256']:
            raise RuntimeError('Input changed during conversion; refusing to publish cached output')
        os.replace(temp, dst)
        # Per-output cache records: stale/missing metadata causes recomputation, never false reuse.
        meta_temp = Path(name + '.json')
        meta_temp.write_text(json.dumps(record, indent=2))
        os.replace(meta_temp, meta)
        return dst
    finally:
        if temp.exists():
            temp.unlink()


def resample_directory(
    input_dir,
    output_dir=None,
    sample_rate=16000,
    channels=1,
    recursive=False,
    method=None,
    workers=1,
    ffmpeg_threads=1,
):
    """
    Resample all audio files in a directory to target sample rate.
    
    Args:
        input_dir: Directory containing audio files
        output_dir: Output directory (if None, overwrites input files)
        sample_rate: Target sample rate (default: 16000 Hz)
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
    
    # Find all audio files in one pass.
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
    
    print(f"Found {len(audio_files)} audio file(s) to resample")
    print("-" * 60)
    
    # Resolve method once for the whole batch.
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
    temp_dir = output_dir / "_temp_resample_to_16k"
    temp_dir.mkdir(parents=True, exist_ok=True)

    def _classify_file(p: Path):
        if _matches_audio_format(p, sample_rate, channels):
            return ("same_sr", p)
        return ("need_resample", p)

    # Classify files in parallel to avoid slow serial ffprobe on large datasets.
    need_files = []
    copy_files = []
    skip_in_place = []
    classify_workers = max(1, min(workers, 32))
    if classify_workers == 1:
        classified = [_classify_file(p) for p in audio_files]
    else:
        with ThreadPoolExecutor(max_workers=classify_workers) as executor:
            classified = list(executor.map(_classify_file, audio_files))

    for cls, p in classified:
        if cls == "same_sr":
            if output_dir == input_dir:
                skip_in_place.append(p)
            else:
                copy_files.append(p)
        else:
            need_files.append(p)

    (temp_dir / "to_resample.txt").write_text(
        "\n".join(str(p) for p in need_files), encoding="utf-8"
    )
    (temp_dir / "to_copy.txt").write_text(
        "\n".join(str(p) for p in copy_files), encoding="utf-8"
    )
    (temp_dir / "to_skip_in_place.txt").write_text(
        "\n".join(str(p) for p in skip_in_place), encoding="utf-8"
    )

    if copy_files:
        print(f"Will copy {len(copy_files)} file(s) already at {sample_rate} Hz")
    if skip_in_place:
        print(f"Will skip {len(skip_in_place)} in-place file(s) already at {sample_rate} Hz")

    converted = 0
    copied = 0
    failed = 0
    processed = 0
    t_start = time.time()
    total_actions = len(copy_files) + len(need_files)
    progress_every = max(100, total_actions // 100) if total_actions else 1

    def _run_one(audio_file: Path):
        if output_dir == input_dir:
            output_path = None
        else:
            rel_path = audio_file.relative_to(input_dir)
            output_path = output_dir / rel_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
        resample_audio(
            audio_file,
            output_path,
            sample_rate,
            channels,
            resolved_method,
            prechecked_need_resample=True,
            ffmpeg_threads=ffmpeg_threads,
        )
        return audio_file

    for audio_file in copy_files:
        try:
            rel_path = audio_file.relative_to(input_dir)
            output_path = output_dir / rel_path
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

    if workers <= 1:
        for audio_file in need_files:
            try:
                _run_one(audio_file)
                converted += 1
            except Exception as e:
                print(f"✗ Failed to resample {audio_file.name}: {e}")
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
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_one, audio_file): audio_file for audio_file in need_files}
            for fut in as_completed(futures):
                audio_file = futures[fut]
                try:
                    fut.result()
                    converted += 1
                except Exception as e:
                    print(f"✗ Failed to resample {audio_file.name}: {e}")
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
    print(
        f"Resampling complete: {converted} resampled, {copied} copied, "
        f"{len(skip_in_place)} skipped(in-place), {failed} failed"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Resample audio files to 16kHz sample rate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Resample a single file
  python resample_to_16k.py input.wav
  
  # Resample with custom output path
  python resample_to_16k.py input.wav -o output.wav
  
  # Resample all audio files in a directory
  python resample_to_16k.py /path/to/directory
  
  # Resample recursively with custom sample rate
  python resample_to_16k.py /path/to/directory -r --sample-rate 22050
        """
    )
    
    parser.add_argument(
        "input",
        help="Input audio file or directory containing audio files"
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Output audio file or directory (overwrites input if not specified)"
    )
    
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate in Hz (default: 16000)"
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
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 4))),
        help="Parallel workers for directory mode (default: auto)"
    )
    parser.add_argument(
        "--ffmpeg-threads",
        type=int,
        default=1,
        help="Threads per ffmpeg process (default: 1, better for many parallel files)",
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    # Convert 'auto' to None
    method = None if args.method == 'auto' else args.method
    
    try:
        if input_path.is_file():
            # Single file conversion
            resample_audio(
                input_path,
                args.output,
                args.sample_rate,
                args.channels,
                method
            )
        elif input_path.is_dir():
            # Directory conversion
            resample_directory(
                input_path,
                args.output,
                args.sample_rate,
                args.channels,
                args.recursive,
                method,
                args.workers,
                args.ffmpeg_threads,
            )
        else:
            print(f"Error: {input_path} is neither a file nor a directory")
            sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
