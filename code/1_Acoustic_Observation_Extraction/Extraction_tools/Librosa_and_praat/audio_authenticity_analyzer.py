#!/usr/bin/env python3
"""Audio authenticity analyzer — Librosa + Praat integration.
Uses librosa for reverberation features (RT60, MFCC, spectrogram)
and Praat for micro-perturbation features (Jitter, Shimmer, HNR, Formants).

Dependencies:
    - librosa, numpy, soundfile, scipy, matplotlib
    - Praat executable (praat or praat_barren)

Usage:
    python audio_authenticity_analyzer.py input.wav [output_dir]
    python audio_authenticity_analyzer.py input_dir/ --recursive
"""

import argparse
import sys
import os
import subprocess
import numpy as np
import librosa
import librosa.display
import soundfile as sf
from scipy.signal import lfilter, butter, filtfilt
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore', category=UserWarning)


# ==================== Librosa feature extraction ====================

def schroeder_rt60(y: np.ndarray, sr: int, top_db: float = 5.0, tail_db: float = 35.0):
    """RT60 estimation via Schroeder integration."""
    if y.ndim > 1:
        y = y.flatten()
    
    # Energy envelope
    frame_length = int(0.025 * sr)  # 25 ms frames
    hop_length = int(0.010 * sr)    # 10 ms hop
    
    n_frames = int((len(y) - frame_length) / hop_length) + 1
    energy = np.zeros(n_frames)
    
    for i in range(n_frames):
        start = i * hop_length
        end = min(start + frame_length, len(y))
        if end > start:
            energy[i] = np.mean(y[start:end] ** 2)
    
    if len(energy) == 0 or np.max(energy) == 0:
        return None
    
    # Convert to dB
    energy_db = 10 * np.log10(energy / (np.max(energy) + 1e-12) + 1e-12)
    
    # Find decay segment
    threshold_high = -5.0
    threshold_low = -25.0
    decay_candidates = []
    in_decay = False
    decay_start = None
    
    for i in range(len(energy_db) - 1):
        if not in_decay and energy_db[i] >= threshold_high:
            in_decay = True
            decay_start = i
        elif in_decay:
            if energy_db[i] <= threshold_low:
                if i - decay_start > 5:
                    decay_candidates.append((decay_start, i))
                in_decay = False
            elif energy_db[i] > threshold_high + 10:
                in_decay = False
    
    # Fallback: use trailing segment if no clear decay
    if not decay_candidates:
        max_analysis_duration = min(5.0, len(y) / sr * 0.05)
        max_analysis_frames = int(max_analysis_duration * sr / hop_length)
        
        if len(energy_db) > max_analysis_frames:
            decay_start = len(energy_db) - max_analysis_frames
            decay_end = len(energy_db)
        else:
            decay_start = 0
            decay_end = len(energy_db)
        
        if decay_end - decay_start < 10:
            return None
        
        decay_energy = energy_db[decay_start:decay_end]
        peak_idx = np.argmax(decay_energy)
        if peak_idx < len(decay_energy) - 5:
            decay_energy = decay_energy[peak_idx:]
    else:
        best_candidate = max(decay_candidates, key=lambda x: x[1] - x[0])
        decay_start, decay_end = best_candidate
        decay_energy = energy_db[decay_start:decay_end]
        peak_idx = 0
    
    if len(decay_energy) < 10:
        return None
    
    # Schroeder integration
    decay_energy_linear = 10 ** (decay_energy / 10)
    edc = np.flip(np.cumsum(np.flip(decay_energy_linear)))
    
    if np.max(edc) > 0:
        edc_db = 10 * np.log10(edc / (np.max(edc) + 1e-12) + 1e-12)
    else:
        return None
    
    # Decay interval
    start_db = -top_db
    end_db = -(top_db + tail_db)
    
    def t_at(target_db: float):
        idx = np.where(edc_db <= target_db)[0]
        if len(idx) > 0:
            frame_idx = idx[0] + peak_idx
            return (decay_start + frame_idx) * hop_length / sr
        return None
    
    t1 = t_at(start_db)
    t2 = t_at(end_db)
    
    if t1 is None or t2 is None or t2 <= t1:
        return None
    
    # Linear extrapolation to -60 dB
    rt60 = (t2 - t1) * (60.0 / tail_db)
    
    # Sanity check
    if rt60 < 0.05 or rt60 > 10.0:
        return None
    
    return rt60


def extract_librosa_features(wav_path: str):
    """Extract audio features with librosa."""
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    duration = len(y) / sr
    
    # Remove DC offset
    y = y - np.mean(y)
    
    # RT60 estimation
    max_segment_duration = 60.0
    rt60_candidates = []
    
    if duration > max_segment_duration:
        segment_duration = min(max_segment_duration, duration / 3)
        segments = [
            (0, segment_duration),
            (duration / 2 - segment_duration / 2, duration / 2 + segment_duration / 2),
            (duration - segment_duration, duration)
        ]
        
        for seg_start_orig, seg_end_orig in segments:
            seg_start = max(0, seg_start_orig)
            seg_end = min(duration, seg_end_orig)
            start_idx = int(seg_start * sr)
            end_idx = int(seg_end * sr)
            y_seg = y[start_idx:end_idx]
            
            if len(y_seg) < sr * 0.5:
                continue
            
            rt60_seg = schroeder_rt60(y_seg, sr)
            if rt60_seg is not None:
                rt60_candidates.append(rt60_seg)
    else:
        rt60 = schroeder_rt60(y, sr)
        if rt60 is not None:
            rt60_candidates.append(rt60)
    
    # Pick most plausible RT60
    if rt60_candidates:
        rt60 = np.median(rt60_candidates)
        if rt60 < 0.05 or rt60 > 10.0:
            rt60 = None
    else:
        rt60 = None
    
    # Other features
    rms = float(librosa.feature.rms(y=y).mean())
    zcr = float(librosa.feature.zero_crossing_rate(y).mean())
    spectral_centroid = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    spectral_rolloff = float(librosa.feature.spectral_rolloff(y=y, sr=sr).mean())
    
    # MFCC
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = [float(x) for x in mfccs.mean(axis=1)]
    mfcc_std = [float(x) for x in mfccs.std(axis=1)]
    
    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=sr//2)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return {
        'duration': duration,
        'sample_rate': sr,
        'audio_data': y,
        'rt60': rt60,
        'rms': rms,
        'zcr': zcr,
        'spectral_centroid': spectral_centroid,
        'spectral_rolloff': spectral_rolloff,
        'mfcc_mean': mfcc_mean,
        'mfcc_std': mfcc_std,
        'mel_spec_db': mel_spec_db,
    }


# ==================== Praat feature extraction ====================

def find_praat_executable(script_dir: Path):
    """Locate Praat executable."""
    configured = os.environ.get("PRAAT_EXECUTABLE", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.exists() and os.access(candidate, os.X_OK):
            return candidate

    # Prefer praat_barren (headless)
    candidates = [
        script_dir / "praat_barren",
        script_dir / "praat",
        Path("/usr/bin/praat"),
        Path("/usr/local/bin/praat"),
    ]
    
    for candidate in candidates:
        if candidate.exists() and os.access(candidate, os.X_OK):
            return candidate
    
    # Search PATH
    try:
        result = subprocess.run(['which', 'praat'], capture_output=True, text=True)
        if result.returncode == 0:
            return Path(result.stdout.strip())
    except:
        pass
    
    return None


def create_praat_script(script_dir: Path):
    """Return path to Praat feature extraction script (reuse on-disk file if present)."""
    praat_script = script_dir / "extract_features.praat"
    if praat_script.exists():
        return praat_script

    # Fallback: write default script
    script_content = Path(__file__).parent.joinpath("extract_features.praat").read_text(encoding="utf-8")
    with open(praat_script, 'w', encoding='utf-8') as f:
        f.write(script_content)

    return praat_script


def extract_praat_features(wav_path: str, script_dir: Path, pitch_floor: float = 75.0, pitch_ceiling: float = 600.0, audio_duration: float = None):
    """Extract audio features with Praat."""
    praat_exe = find_praat_executable(script_dir)
    if praat_exe is None:
        print("Warning: Praat executable not found; skipping Praat features", file=sys.stderr)
        return None

    praat_script = create_praat_script(script_dir)
    temp_output = script_dir / "temp_praat_output.txt"

    # Dynamic timeout: at least 60 s, +0.5 s per second of audio, cap 600 s
    if audio_duration is None:
        try:
            import soundfile as sf
            info = sf.info(wav_path)
            audio_duration = info.duration
        except Exception:
            audio_duration = 60.0

    timeout = max(60, min(600, int(60 + audio_duration * 0.5)))

    cmd = [
        str(praat_exe),
        "--run",
        str(praat_script),
        str(Path(wav_path).absolute()),
        str(temp_output.absolute()),
        str(pitch_floor),
        str(pitch_ceiling)
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(script_dir),
            timeout=timeout
        )

        if result.returncode != 0:
            print(f"Warning: Praat failed: {result.stderr}", file=sys.stderr)
            return None

        if not temp_output.exists():
            return None

        results = {}
        with open(temp_output, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    try:
                        if value.lower() in ['undefined', 'nan', '']:
                            results[key] = None
                        else:
                            results[key] = float(value)
                    except ValueError:
                        results[key] = None

        if temp_output.exists():
            temp_output.unlink()

        return results

    except subprocess.TimeoutExpired:
        print("Warning: Praat timed out", file=sys.stderr)
        return None
    except Exception as e:
        print(f"Warning: Praat feature extraction failed: {e}", file=sys.stderr)
        return None


# ==================== Authenticity assessment ====================

def assess_authenticity(librosa_features: dict, praat_features: dict):
    """Assess audio authenticity from extracted features."""
    scores = {}
    warnings_list = []
    
    # RT60 assessment
    if librosa_features.get('rt60') is not None:
        rt60 = librosa_features['rt60']
        if rt60 < 0.05:
            scores['rt60'] = 'Abnormal'
            warnings_list.append(f"RT60 unusually low ({rt60:.3f}s); measurement may be unreliable")
        elif rt60 < 0.1:
            scores['rt60'] = 'Very short reverb'
        elif rt60 < 0.5:
            scores['rt60'] = 'Normal'
        elif rt60 < 2.0:
            scores['rt60'] = 'Normal'
        elif rt60 < 5.0:
            scores['rt60'] = 'Long reverb'
        else:
            scores['rt60'] = 'Abnormal'
            warnings_list.append(f"RT60 unusually high ({rt60:.3f}s); measurement may be unreliable")
    else:
        scores['rt60'] = 'Not assessable'
        warnings_list.append("Could not estimate RT60")
    
    # Jitter assessment
    if praat_features and praat_features.get('Jitter (local)') is not None:
        jitter = praat_features['Jitter (local)'] * 100
        if jitter < 0.1:
            scores['jitter'] = 'Very low (possibly synthetic)'
            warnings_list.append(f"Very low jitter ({jitter:.3f}%); possibly synthetic speech")
        elif jitter < 0.5:
            scores['jitter'] = 'Low'
        elif jitter < 1.0:
            scores['jitter'] = 'Normal'
        elif jitter < 2.0:
            scores['jitter'] = 'Slightly high'
        else:
            scores['jitter'] = 'Abnormally high'
            warnings_list.append(f"Abnormally high jitter ({jitter:.3f}%); speech may sound unnatural")
    else:
        scores['jitter'] = 'Not assessable'
    
    # Shimmer assessment
    if praat_features and praat_features.get('Shimmer (local)') is not None:
        shimmer = praat_features['Shimmer (local)'] * 100
        if shimmer < 0.5:
            scores['shimmer'] = 'Very low (possibly synthetic)'
            warnings_list.append(f"Very low shimmer ({shimmer:.3f}%); possibly synthetic speech")
        elif shimmer < 2.0:
            scores['shimmer'] = 'Low'
        elif shimmer < 5.0:
            scores['shimmer'] = 'Normal'
        elif shimmer < 10.0:
            scores['shimmer'] = 'Slightly high'
        else:
            scores['shimmer'] = 'Abnormally high'
            warnings_list.append(f"Abnormally high shimmer ({shimmer:.3f}%); speech may sound unnatural")
    else:
        scores['shimmer'] = 'Not assessable'
    
    # HNR assessment
    if praat_features and praat_features.get('HNR (mean)') is not None:
        hnr = praat_features['HNR (mean)']
        if hnr < 5:
            scores['hnr'] = 'Low (noisy)'
            warnings_list.append(f"Low HNR ({hnr:.2f} dB); poor speech clarity")
        elif hnr < 10:
            scores['hnr'] = 'Moderate'
        elif hnr < 20:
            scores['hnr'] = 'Normal'
        else:
            scores['hnr'] = 'High (clear)'
    else:
        scores['hnr'] = 'Not assessable'
    
    # MFCC assessment (regularity check)
    mfcc_std = librosa_features.get('mfcc_std', [])
    if mfcc_std:
        mfcc_std_mean = np.mean(mfcc_std)
        if mfcc_std_mean < 1.0:
            scores['mfcc'] = 'Abnormally stable (possibly synthetic)'
            warnings_list.append("MFCC variation abnormally stable; possibly synthetic speech")
        elif mfcc_std_mean < 5.0:
            scores['mfcc'] = 'Stable'
        elif mfcc_std_mean < 15.0:
            scores['mfcc'] = 'Normal'
        else:
            scores['mfcc'] = 'Highly variable'
    else:
        scores['mfcc'] = 'Not assessable'

    normal_count = sum(1 for v in scores.values() if v == 'Normal')
    warning_count = len(warnings_list)

    if warning_count >= 3:
        overall = 'Suspicious (possibly synthetic or unnatural)'
    elif warning_count >= 2:
        overall = 'Needs attention'
    elif warning_count >= 1:
        overall = 'Mostly normal'
    else:
        overall = 'Normal'
    
    return {
        'scores': scores,
        'warnings': warnings_list,
        'overall': overall,
        'normal_count': normal_count,
        'warning_count': warning_count
    }


# ==================== Visualization ====================

def create_visualizations(librosa_features: dict, output_dir: Path, filename_stem: str):
    """Create visualization plots."""
    y = librosa_features['audio_data']
    sr = librosa_features['sample_rate']
    mel_spec_db = librosa_features['mel_spec_db']
    time_axis = np.linspace(0, len(y) / sr, len(y))
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    times = librosa.frames_to_time(range(len(spectral_centroids)), sr=sr)
    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_db = librosa.power_to_db(rms**2, ref=np.max)
    times_rms = librosa.frames_to_time(range(len(rms_db)), sr=sr, hop_length=hop_length)
    mfcc_mean = librosa_features['mfcc_mean']
    mfcc_std = librosa_features['mfcc_std']
    x_pos = np.arange(len(mfcc_mean))
    
    # Combined figure
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Waveform
    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(time_axis, y, linewidth=0.5, alpha=0.7)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Waveform')
    ax1.grid(True, alpha=0.3)
    
    # 2. Mel spectrogram
    ax2 = plt.subplot(3, 2, 2)
    librosa.display.specshow(
        mel_spec_db,
        x_axis='time',
        y_axis='mel',
        sr=sr,
        fmax=sr//2,
        cmap='viridis',
        ax=ax2
    )
    ax2.set_title('Mel Spectrogram')
    plt.colorbar(ax2.collections[0], ax=ax2, format='%+2.0f dB')
    
    # 3. MFCC
    ax3 = plt.subplot(3, 2, 3)
    librosa.display.specshow(
        mfccs,
        x_axis='time',
        sr=sr,
        ax=ax3,
        cmap='coolwarm'
    )
    ax3.set_title('MFCC (13 coefficients)')
    plt.colorbar(ax3.collections[0], ax=ax3)
    
    # 4. Spectral centroid
    ax4 = plt.subplot(3, 2, 4)
    ax4.plot(times, spectral_centroids, linewidth=2, color='r')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Frequency (Hz)')
    ax4.set_title('Spectral Centroid')
    ax4.grid(True, alpha=0.3)
    
    # 5. Energy envelope (for RT60 visualization)
    ax5 = plt.subplot(3, 2, 5)
    ax5.plot(times_rms, rms_db, linewidth=1.5, color='b')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Energy (dB)')
    ax5.set_title('Energy Envelope (for RT60 estimation)')
    if librosa_features.get('rt60') is not None:
        ax5.axvline(x=librosa_features['rt60'], color='r', linestyle='--', 
                   label=f"RT60 = {librosa_features['rt60']:.3f}s")
        ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. MFCC statistics
    ax6 = plt.subplot(3, 2, 6)
    ax6.bar(x_pos - 0.2, mfcc_mean, 0.4, label='Mean', alpha=0.7)
    ax6.bar(x_pos + 0.2, mfcc_std, 0.4, label='Std', alpha=0.7)
    ax6.set_xlabel('MFCC Coefficient')
    ax6.set_ylabel('Value')
    ax6.set_title('MFCC Statistics')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels([f'C{i}' for i in range(len(mfcc_mean))])
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save combined figure
    output_path = output_dir / f"{filename_stem}_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Also save six standalone plots
    # 1. Waveform
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time_axis, y, linewidth=0.5, alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title('Waveform')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}_analysis_01_waveform.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2. Mel Spectrogram
    fig, ax = plt.subplots(figsize=(10, 4))
    librosa.display.specshow(
        mel_spec_db,
        x_axis='time',
        y_axis='mel',
        sr=sr,
        fmax=sr // 2,
        cmap='viridis',
        ax=ax
    )
    ax.set_title('Mel Spectrogram')
    fig.colorbar(ax.collections[0], ax=ax, format='%+2.0f dB')
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}_analysis_02_mel_spectrogram.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. MFCC
    fig, ax = plt.subplots(figsize=(10, 4))
    librosa.display.specshow(
        mfccs,
        x_axis='time',
        sr=sr,
        ax=ax,
        cmap='coolwarm'
    )
    ax.set_title('MFCC (13 coefficients)')
    fig.colorbar(ax.collections[0], ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}_analysis_03_mfcc.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 4. Spectral Centroid
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, spectral_centroids, linewidth=2, color='r')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title('Spectral Centroid')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}_analysis_04_spectral_centroid.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 5. Energy Envelope
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times_rms, rms_db, linewidth=1.5, color='b')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Energy (dB)')
    ax.set_title('Energy Envelope (for RT60 estimation)')
    if librosa_features.get('rt60') is not None:
        ax.axvline(
            x=librosa_features['rt60'],
            color='r',
            linestyle='--',
            label=f"RT60 = {librosa_features['rt60']:.3f}s"
        )
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}_analysis_05_energy_envelope.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 6. MFCC Statistics
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x_pos - 0.2, mfcc_mean, 0.4, label='Mean', alpha=0.7)
    ax.bar(x_pos + 0.2, mfcc_std, 0.4, label='Std', alpha=0.7)
    ax.set_xlabel('MFCC Coefficient')
    ax.set_ylabel('Value')
    ax.set_title('MFCC Statistics')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'C{i}' for i in range(len(mfcc_mean))])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}_analysis_06_mfcc_stats.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return output_path


# ==================== Report generation ====================

def generate_report(librosa_features: dict, praat_features: dict, authenticity: dict, 
                   wav_path: str, image_path: Path = None):
    """Generate Markdown report."""
    lines = [
        "# Audio Authenticity Analysis Report",
        "",
        f"**Input file:** `{wav_path}`",
        "",
        "## Overall Assessment",
        "",
        f"**Overall:** {authenticity['overall']}",
        f"**Normal metrics:** {authenticity['normal_count']}",
        f"**Warnings:** {authenticity['warning_count']}",
        "",
    ]
    
    if authenticity['warnings']:
        lines.extend([
            "### Warnings",
            "",
        ])
        for warning in authenticity['warnings']:
            lines.append(f"- ⚠️ {warning}")
        lines.append("")
    
    lines.extend([
        "## Basic Info",
        "",
        "| Parameter | Value |",
        "|------|-----|",
        f"| Sample rate | {librosa_features['sample_rate']} Hz |",
        f"| Duration | {librosa_features['duration']:.3f} s |",
        "",
        "## Librosa Features (Reverberation Analysis)",
        "",
        "### RT60 Reverberation Time",
        "",
        "| Metric | Value | Assessment |",
        "|------|-----|------|",
    ])
    
    if librosa_features.get('rt60') is not None:
        rt60_val = librosa_features['rt60']
        lines.append(f"| RT60 | {rt60_val:.3f} s | {authenticity['scores'].get('rt60', 'N/A')} |")
    else:
        lines.append("| RT60 | Not estimated | Not assessable |")
    
    lines.extend([
        "",
        "### Time-Domain Features",
        "",
        "| Metric | Value |",
        "|------|-----|",
        f"| RMS (root mean square) | {librosa_features['rms']:.6f} |",
        f"| ZCR (zero crossing rate) | {librosa_features['zcr']:.6f} |",
        "",
        "### Frequency-Domain Features",
        "",
        "| Metric | Value |",
        "|------|-----|",
        f"| Spectral centroid | {librosa_features['spectral_centroid']:.2f} Hz |",
        f"| Spectral rolloff | {librosa_features['spectral_rolloff']:.2f} Hz |",
        "",
        "### MFCC Features",
        "",
        "| Coefficient | Mean | Std Dev | Assessment |",
        "|------|------|--------|------|",
    ])
    
    mfcc_mean = librosa_features['mfcc_mean']
    mfcc_std = librosa_features['mfcc_std']
    for i, (mean_val, std_val) in enumerate(zip(mfcc_mean, mfcc_std)):
        lines.append(f"| MFCC {i} | {mean_val:.6f} | {std_val:.6f} | - |")
    
    lines.append(f"| **MFCC overall** | - | - | {authenticity['scores'].get('mfcc', 'N/A')} |")
    
    if praat_features:
        lines.extend([
            "",
            "## Praat Features (Micro-Perturbation Analysis)",
            "",
            "### Jitter (F0 perturbation)",
            "",
            "| Metric | Value | Assessment |",
            "|------|-----|------|",
        ])
        
        if praat_features.get('Jitter (local)') is not None:
            jitter = praat_features['Jitter (local)'] * 100
            lines.append(f"| Jitter (local) | {jitter:.3f} % | {authenticity['scores'].get('jitter', 'N/A')} |")
        
        if praat_features.get('Jitter (rap)') is not None:
            jitter_rap = praat_features['Jitter (rap)'] * 100
            lines.append(f"| Jitter (rap) | {jitter_rap:.3f} % | - |")
        
        if praat_features.get('Jitter (ppq5)') is not None:
            jitter_ppq5 = praat_features['Jitter (ppq5)'] * 100
            lines.append(f"| Jitter (ppq5) | {jitter_ppq5:.3f} % | - |")
        
        lines.extend([
            "",
            "### Shimmer (Amplitude Perturbation)",
            "",
            "| Metric | Value | Assessment |",
            "|------|-----|------|",
        ])
        
        if praat_features.get('Shimmer (local)') is not None:
            shimmer = praat_features['Shimmer (local)'] * 100
            lines.append(f"| Shimmer (local) | {shimmer:.3f} % | {authenticity['scores'].get('shimmer', 'N/A')} |")
        
        if praat_features.get('Shimmer (local, dB)') is not None:
            shimmer_db = praat_features['Shimmer (local, dB)']
            lines.append(f"| Shimmer (local, dB) | {shimmer_db:.3f} dB | - |")
        
        if praat_features.get('Shimmer (apq3)') is not None:
            shimmer_apq3 = praat_features['Shimmer (apq3)'] * 100
            lines.append(f"| Shimmer (apq3) | {shimmer_apq3:.3f} % | - |")
        
        lines.extend([
            "",
            "### HNR (Harmonics-to-Noise Ratio)",
            "",
            "| Metric | Value | Assessment |",
            "|------|-----|------|",
        ])
        
        if praat_features.get('HNR (mean)') is not None:
            hnr = praat_features['HNR (mean)']
            lines.append(f"| HNR (mean) | {hnr:.2f} dB | {authenticity['scores'].get('hnr', 'N/A')} |")
        
        lines.extend([
            "",
            "### Fundamental Frequency",
            "",
            "| Metric | Value |",
            "|------|-----|",
        ])
        
        if praat_features.get('Mean pitch') is not None:
            lines.append(f"| Mean pitch | {praat_features['Mean pitch']:.2f} Hz |")
        if praat_features.get('Std dev pitch') is not None:
            lines.append(f"| Pitch std dev | {praat_features['Std dev pitch']:.2f} Hz |")
        if praat_features.get('Min pitch') is not None:
            lines.append(f"| Min pitch | {praat_features['Min pitch']:.2f} Hz |")
        if praat_features.get('Max pitch') is not None:
            lines.append(f"| Max pitch | {praat_features['Max pitch']:.2f} Hz |")
        
        lines.extend([
            "",
            "### Formants",
            "",
            "| Metric | Value |",
            "|------|-----|",
        ])
        
        if praat_features.get('Formant1 (mean)') is not None:
            lines.append(f"| Formant 1 (F1) | {praat_features['Formant1 (mean)']:.2f} Hz |")
        if praat_features.get('Formant2 (mean)') is not None:
            lines.append(f"| Formant 2 (F2) | {praat_features['Formant2 (mean)']:.2f} Hz |")
        if praat_features.get('Formant3 (mean)') is not None:
            lines.append(f"| Formant 3 (F3) | {praat_features['Formant3 (mean)']:.2f} Hz |")
    else:
        lines.extend([
            "",
            "## Praat Features (Micro-Perturbation Analysis)",
            "",
            "⚠️ **Could not extract Praat features** (Praat executable not found or execution failed)",
            "",
        ])
    
    if image_path and image_path.exists():
        lines.extend([
            "",
            "## Visualizations",
            "",
            f"![Audio Analysis]({image_path.name})",
            "",
        ])
    
    return "\n".join(lines)


# ==================== Main ====================

def process_audio_file(wav_path: str, output_dir: Path, script_dir: Path, 
                       pitch_floor: float = 75.0, pitch_ceiling: float = 600.0,
                       save_images: bool = True):
    """Process a single audio file."""
    wav_path = Path(wav_path).absolute()
    filename_stem = wav_path.stem
    
    print(f"Processing: {wav_path.name}")
    print("-" * 60)
    
    print("Extracting Librosa features...")
    try:
        librosa_features = extract_librosa_features(str(wav_path))
    except Exception as e:
        print(f"Error: Librosa feature extraction failed: {e}", file=sys.stderr)
        return False

    print("Extracting Praat features...")
    praat_features = extract_praat_features(str(wav_path), script_dir, pitch_floor, pitch_ceiling, 
                                            audio_duration=librosa_features.get('duration'))

    print("Assessing authenticity...")
    authenticity = assess_authenticity(librosa_features, praat_features or {})

    image_path = None
    if save_images:
        print("Generating visualizations...")
        try:
            image_path = create_visualizations(librosa_features, output_dir, filename_stem)
            print(f"  Saved visualization: {image_path.name}")
        except Exception as e:
            print(f"  Warning: visualization failed: {e}", file=sys.stderr)

    print("Generating report...")
    report = generate_report(librosa_features, praat_features, authenticity, str(wav_path), image_path)

    output_file = output_dir / f"{filename_stem}_analysis.md"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"Report saved: {output_file.name}")
    print(f"Overall assessment: {authenticity['overall']}")
    if authenticity['warnings']:
        print(f"Warnings: {len(authenticity['warnings'])}")
    print()
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Audio authenticity analyzer — Librosa + Praat integration"
    )
    parser.add_argument(
        "input",
        help="Input WAV file or directory containing WAV files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: results/ under script directory)"
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process subdirectories recursively"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose output already exists"
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Do not generate visualization images"
    )
    parser.add_argument(
        "--pitch-floor",
        type=float,
        default=75.0,
        help="Praat minimum pitch (Hz), default 75"
    )
    parser.add_argument(
        "--pitch-ceiling",
        type=float,
        default=600.0,
        help="Praat maximum pitch (Hz), default 600"
    )
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent.absolute()
    
    input_path = Path(args.input).absolute()
    if not input_path.exists():
        print(f"Error: input path does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)
    
    if args.output_dir:
        output_dir = Path(args.output_dir).absolute()
    else:
        output_dir = script_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    wav_files = []
    if input_path.is_file():
        if input_path.suffix.lower() == '.wav':
            wav_files = [input_path]
        else:
            print(f"Error: {input_path} is not a WAV file", file=sys.stderr)
            sys.exit(1)
    elif input_path.is_dir():
        if args.recursive:
            wav_files = list(input_path.rglob("*.wav"))
        else:
            wav_files = list(input_path.glob("*.wav"))
    else:
        print(f"Error: {input_path} is not a file or directory", file=sys.stderr)
        sys.exit(1)
    
    if not wav_files:
        print("Error: no WAV files found", file=sys.stderr)
        sys.exit(1)
    
    print(f"Found {len(wav_files)} WAV file(s)")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    print()
    
    success_count = 0
    error_count = 0
    
    for i, wav_file in enumerate(wav_files, 1):
        print(f"[{i}/{len(wav_files)}] ", end="")
        
        try:
            rel_path = wav_file.relative_to(input_path)
            output_file = output_dir / rel_path.parent / f"{wav_file.stem}_analysis.md"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            file_output_dir = output_file.parent
        except ValueError:
            output_file = output_dir / f"{wav_file.stem}_analysis.md"
            file_output_dir = output_dir
        
        if args.skip_existing and output_file.exists():
            print(f"Skipping: {wav_file.name} (output already exists)")
            success_count += 1
            continue
        
        try:
            success = process_audio_file(
                str(wav_file),
                file_output_dir,
                script_dir,
                args.pitch_floor,
                args.pitch_ceiling,
                save_images=not args.no_images
            )
            if success:
                success_count += 1
            else:
                error_count += 1
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            error_count += 1
    
    print("=" * 60)
    print(f"Done: {success_count} succeeded, {error_count} failed")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
