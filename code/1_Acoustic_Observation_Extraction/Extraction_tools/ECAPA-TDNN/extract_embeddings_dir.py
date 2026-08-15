#!/usr/bin/env python3
"""
Wrapper script for extract_embeddings.py that supports --wav_dir and --recursive.

This script:
1. Finds all WAV files in the specified directory (optionally recursively)
2. Creates a temporary wav_list file
3. Calls extract_embeddings.py with the generated wav_list
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
import subprocess
from typing import List, Tuple

import numpy as np


def find_wav_files(wav_dir, recursive=False):
    """Find all WAV files in the directory."""
    wav_dir = Path(wav_dir)
    if not wav_dir.exists():
        raise ValueError(f"Directory not found: {wav_dir}")
    
    if recursive:
        wav_files = list(wav_dir.rglob("*.wav"))
    else:
        wav_files = list(wav_dir.glob("*.wav"))
    
    return sorted(wav_files)


def create_wav_list(wav_files, output_file, wav_dir=None):
    """Create a wav_list file from a list of WAV file paths."""
    wav_root = Path(wav_dir).resolve() if wav_dir else None
    with open(output_file, 'w') as f:
        for wav_file in wav_files:
            abs_path = str(wav_file.resolve())
            if wav_root is not None:
                try:
                    rel = wav_file.resolve().relative_to(wav_root)
                    utt_id = str(rel.with_suffix("")).replace("\\", "/")
                except ValueError:
                    utt_id = wav_file.stem
            else:
                utt_id = wav_file.stem
            f.write(f"{utt_id} {abs_path}\n")


def _parse_embedding_line(line: str) -> Tuple[str, np.ndarray]:
    """
    Parse a line from embedding txt.
    Supports two formats:
    1) utt_id start end emb_0 emb_1 ...
    2) utt_id emb_0 emb_1 ...
    """
    parts = line.strip().split()
    if not parts:
        raise ValueError("Empty line")
    utt_id = parts[0]

    def _is_float(x: str) -> bool:
        try:
            float(x)
            return True
        except Exception:
            return False

    vec_parts: List[str]
    if len(parts) >= 4 and _is_float(parts[1]) and _is_float(parts[2]):
        # Has start/end timestamps
        vec_parts = parts[3:]
    else:
        vec_parts = parts[1:]

    if not vec_parts:
        raise ValueError(f"No embedding values found in line: {line!r}")

    vec = np.asarray([float(x) for x in vec_parts], dtype=np.float32)
    return utt_id, vec


def _load_embeddings_from_file(txt_path: Path) -> np.ndarray:
    """Load all segment embeddings for a single utterance."""
    embs: List[np.ndarray] = []
    with txt_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                _utt_id, vec = _parse_embedding_line(line)
                embs.append(vec)
            except Exception as e:
                print(f"Warning: failed to parse line in {txt_path.name}: {e}", file=sys.stderr)
                continue

    if not embs:
        return np.zeros((0, 0), dtype=np.float32)

    arr = np.stack(embs, axis=0)
    # L2-normalize to ensure dot product == cosine similarity
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    arr = arr / norms
    return arr


def _compute_score_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity matrix between segments.
    Assumes embeddings are L2-normalized.
    """
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return np.dot(embeddings, embeddings.T)


def _compute_adjacent_scores(score_matrix: np.ndarray) -> List[float]:
    """Adjacent-window scores: main diagonal's upper neighbor."""
    if score_matrix.shape[0] < 2:
        return []
    return [float(score_matrix[i, i + 1]) for i in range(score_matrix.shape[0] - 1)]


def _compute_similarity_metrics(score_matrix: np.ndarray, adjacent_scores: List[float]) -> dict:
    """
    Compute simple stability / similarity metrics, mirroring evaluate_speaker_stability.py.
    """
    metrics = {}
    if len(adjacent_scores) == 0:
        metrics["mean_adjacent_score"] = float("nan")
        metrics["std_adjacent_score"] = float("nan")
        metrics["min_adjacent_score"] = float("nan")
        metrics["max_adjacent_score"] = float("nan")
        metrics["stability_score"] = float("nan")
        metrics["coefficient_of_variation"] = float("nan")

        n = score_matrix.shape[0]
        if n <= 1:
            metrics["mean_global_score"] = float("nan")
            metrics["std_global_score"] = float("nan")
        else:
            upper = score_matrix[np.triu_indices(n, k=1)]
            if len(upper) > 0:
                metrics["mean_global_score"] = float(np.mean(upper))
                metrics["std_global_score"] = float(np.std(upper))
            else:
                metrics["mean_global_score"] = float("nan")
                metrics["std_global_score"] = float("nan")
        return metrics

    metrics["mean_adjacent_score"] = float(np.mean(adjacent_scores))
    metrics["std_adjacent_score"] = float(np.std(adjacent_scores)) if len(adjacent_scores) > 1 else 0.0
    metrics["min_adjacent_score"] = float(np.min(adjacent_scores))
    metrics["max_adjacent_score"] = float(np.max(adjacent_scores))

    n = score_matrix.shape[0]
    upper = score_matrix[np.triu_indices(n, k=1)]
    if len(upper) > 0:
        metrics["mean_global_score"] = float(np.mean(upper))
        metrics["std_global_score"] = float(np.std(upper)) if len(upper) > 1 else 0.0
    else:
        metrics["mean_global_score"] = float("nan")
        metrics["std_global_score"] = float("nan")

    # Use mean adjacent score as a simple stability proxy
    metrics["stability_score"] = metrics["mean_adjacent_score"]
    if metrics["mean_adjacent_score"] > 0:
        metrics["coefficient_of_variation"] = float(
            metrics["std_adjacent_score"] / metrics["mean_adjacent_score"]
        )
    else:
        metrics["coefficient_of_variation"] = float("inf")

    return metrics


def compute_similarity_for_directory(out_dir: Path, file_suffix: str = ".txt") -> None:
    """
    For each per-utterance embedding file in out_dir, compute cosine similarity
    matrix and simple metrics, and save a summary txt alongside.
    """
    if not out_dir.exists():
        print(f"Warning: out_dir does not exist, skip similarity computation: {out_dir}", file=sys.stderr)
        return

    txt_files = sorted(
        p
        for p in out_dir.rglob(f"*{file_suffix}")
        if p.is_file() and not p.name.endswith("_similarity.txt")
    )
    if not txt_files:
        print(f"Warning: no embedding files found in {out_dir} with suffix {file_suffix}", file=sys.stderr)
        return

    print(f"Computing cosine similarity metrics for {len(txt_files)} embedding file(s) in {out_dir}")

    for txt_path in txt_files:
        embs = _load_embeddings_from_file(txt_path)
        if embs.size == 0 or embs.shape[0] < 2:
            # Not enough segments to compute pairwise scores
            continue

        score_matrix = _compute_score_matrix(embs)
        adjacent_scores = _compute_adjacent_scores(score_matrix)

        summary_path = txt_path.with_name(txt_path.stem + "_similarity.txt")
        with summary_path.open("w", encoding="utf-8") as f:
            f.write(f"# Adjacent cosine similarity scores derived from embeddings in {txt_path.name}\n")
            f.write(f"num_segments = {embs.shape[0]}\n")
            f.write(f"adjacent_similarities = {adjacent_scores}\n")

        # 用户不需要原始每段 embedding 的 txt，计算完相似度后删除原 txt
        try:
            txt_path.unlink()
        except Exception as e:
            print(f"Warning: failed to remove embedding file {txt_path}: {e}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Extract ECAPA-TDNN embeddings from a directory of WAV files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Arguments for this wrapper
    parser.add_argument(
        "--wav_dir",
        type=str,
        required=True,
        help="Directory containing WAV files",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for WAV files in subdirectories",
    )
    
    # All other arguments are passed through to extract_embeddings.py
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to a trained ECAPAModel checkpoint",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default=None,
        help="Output txt file to store embeddings (mutually exclusive with --out_dir)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory for per-utterance embedding files",
    )
    parser.add_argument(
        "--file_suffix",
        type=str,
        default=".txt",
        help="Suffix for per-utterance output files when using --out_dir",
    )
    parser.add_argument(
        "--C",
        type=int,
        default=1024,
        help="Channel size for the speaker encoder",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Computation device: 'cuda' or 'cpu'",
    )
    parser.add_argument(
        "--full_utterance",
        action="store_true",
        help="Extract one embedding per wav (disable sliding-window chunking)",
    )
    parser.add_argument(
        "--segment_sec",
        type=float,
        default=6.0,
        help="Chunk window length in seconds",
    )
    parser.add_argument(
        "--hop_sec",
        type=float,
        default=3.0,
        help="Hop size in seconds for chunk mode",
    )
    parser.add_argument(
        "--pad_last",
        action="store_true",
        help="In chunk mode, pad the last incomplete chunk with zeros",
    )
    parser.add_argument(
        "--with_times",
        action="store_true",
        help="In chunk mode, include start/end time in each output line",
    )
    
    args = parser.parse_args()
    
    # Find WAV files
    try:
        wav_files = find_wav_files(args.wav_dir, args.recursive)
    except Exception as e:
        print(f"Error finding WAV files: {e}", file=sys.stderr)
        sys.exit(1)
    
    if not wav_files:
        print(f"No WAV files found in {args.wav_dir}", file=sys.stderr)
        sys.exit(1)
    
    print(f"Found {len(wav_files)} WAV file(s) in {args.wav_dir}")
    
    # Create temporary wav_list file
    script_dir = Path(__file__).parent
    with tempfile.NamedTemporaryFile(mode='w', suffix='.wav_list', delete=False, dir=script_dir) as f:
        wav_list_path = f.name
        try:
            create_wav_list(wav_files, wav_list_path, wav_dir=args.wav_dir)
            
            # Build command for extract_embeddings.py
            cmd = [
                sys.executable,
                str(script_dir / "extract_embeddings.py"),
                "--model_path", args.model_path,
                "--wav_list", wav_list_path,
            ]
            
            # Add optional arguments
            if args.out_path:
                cmd.extend(["--out_path", args.out_path])
            if args.out_dir:
                cmd.extend(["--out_dir", args.out_dir])
            if args.file_suffix:
                cmd.extend(["--file_suffix", args.file_suffix])
            if args.C:
                cmd.extend(["--C", str(args.C)])
            if args.device:
                cmd.extend(["--device", args.device])
            if args.full_utterance:
                cmd.append("--full_utterance")
            if args.segment_sec:
                cmd.extend(["--segment_sec", str(args.segment_sec)])
            if args.hop_sec:
                cmd.extend(["--hop_sec", str(args.hop_sec)])
            if args.pad_last:
                cmd.append("--pad_last")
            if args.with_times:
                cmd.append("--with_times")
            
            # Run extract_embeddings.py
            result = subprocess.run(cmd, cwd=script_dir)

            # If embeddings were written to a directory, also compute cosine similarity metrics
            if result.returncode == 0 and args.out_dir:
                try:
                    compute_similarity_for_directory(Path(args.out_dir), file_suffix=args.file_suffix)
                except Exception as e:
                    print(f"Warning: failed to compute similarity metrics: {e}", file=sys.stderr)

            sys.exit(result.returncode)
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(wav_list_path)
            except Exception:
                pass


if __name__ == "__main__":
    main()
