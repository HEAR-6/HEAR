#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Respiro-en Breath Detection Script - Batch Processing
Process all audio files in a directory recursively.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from modules import DetectionNet, BreathDetector


def find_wav_files(directory, recursive=True):
    """Find all .wav files in directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    
    if recursive:
        return list(directory.rglob("*.wav"))
    else:
        return list(directory.glob("*.wav"))


def main():
    parser = argparse.ArgumentParser(
        description='Respiro-en: Batch Breath Detection for Directory',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        'input_dir',
        type=str,
        help='Path to the input directory containing audio files'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default='respiro-en.pt',
        help='Path to the model checkpoint file (default: respiro-en.pt)'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.064,
        help='Detection threshold (default: 0.064)'
    )
    
    parser.add_argument(
        '--min_length',
        type=int,
        default=20,
        help='Minimum breath segment length in milliseconds (default: 20)'
    )
    
    parser.add_argument(
        '--recursive',
        action='store_true',
        help='Recursively process subdirectories'
    )
    
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Skip files if output already exists'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print verbose output'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        choices=['cuda', 'cpu'],
        help='Device for inference (default: auto detect)'
    )
    parser.add_argument(
        '--prefetch',
        dest='prefetch',
        action='store_true',
        default=True,
        help='Overlap CPU decode/features with GPU inference (default: on)',
    )
    parser.add_argument(
        '--no-prefetch',
        dest='prefetch',
        action='store_false',
        help='Disable prefetch (simpler, slower on GPU)',
    )
    parser.add_argument(
        '--progress-every',
        type=int,
        default=50,
        help='Print progress every N processed files (0 to disable)',
    )
    parser.add_argument(
        '--full-output',
        action='store_true',
        help='Write verbose output including IntervalTree dump (slower I/O)',
    )

    args = parser.parse_args()
    
    # Find all WAV files
    wav_files = find_wav_files(args.input_dir, recursive=args.recursive)
    
    if not wav_files:
        print(f"No WAV files found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(wav_files)} WAV file(s) to process")
    print(f"Output directory: {output_dir}")

    # Load model once for all files (major speedup vs per-file subprocess).
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.verbose:
        print(f"Using device: {device}")
        print(f"Loading model from: {args.model_path}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = DetectionNet().to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    detector = BreathDetector(model, device=device)

    def output_path_for(wav_file: Path) -> Path:
        if args.recursive:
            rel_path = wav_file.relative_to(Path(args.input_dir))
            out = output_dir / rel_path.with_name(f"{rel_path.stem}_breath_intervals.txt")
            out.parent.mkdir(parents=True, exist_ok=True)
            return out
        return output_dir / f"{wav_file.stem}_breath_intervals.txt"

    def write_result(output_file: Path, wav_file: Path, tree):
        intervals = sorted(tree)
        lines = []
        if args.full_output:
            lines.extend(
                [
                    f"Input file: {wav_file}",
                    f"Threshold: {args.threshold}, Min length: {args.min_length} ms",
                    f"Found {len(intervals)} breath segment(s):",
                    "",
                ]
            )
        else:
            lines.append(
                f"# file={wav_file.name} threshold={args.threshold} min_length={args.min_length} n={len(intervals)}"
            )
        if intervals:
            for i, interval in enumerate(intervals, 1):
                start_time = interval.begin
                end_time = interval.end
                duration = end_time - start_time
                lines.append(
                    f"Segment {i}: {start_time:.2f}s - {end_time:.2f}s (duration: {duration:.2f}s)"
                )
        else:
            lines.append("No breath segments detected.")
        if args.full_output:
            lines.append("")
            lines.append(f"IntervalTree: {tree}")
        output_file.write_text("\n".join(lines), encoding="utf-8")

    pending = []
    for wav_file in sorted(wav_files):
        output_file = output_path_for(wav_file)
        if args.skip_existing and output_file.exists():
            if args.verbose:
                print(f"  Skipping {wav_file.name} (output exists)")
            continue
        pending.append((wav_file, output_file))

    processed = 0
    skipped = len(wav_files) - len(pending)
    failed = 0
    t0 = time.perf_counter()

    def maybe_progress():
        if args.progress_every and processed and processed % args.progress_every == 0:
            elapsed = time.perf_counter() - t0
            rate = processed / elapsed if elapsed > 0 else 0
            print(
                f"  respiro: {processed} done, {rate:.2f} files/s, {elapsed:.0f}s elapsed",
                flush=True,
            )

    if not pending:
        print("Nothing to do (all skipped or empty).")
    elif args.prefetch and len(pending) > 1:
        ex = ThreadPoolExecutor(max_workers=1)

        def load_pair(pair):
            wav_file, _ = pair
            return detector.load_features(str(wav_file))

        it = iter(pending)
        first = next(it)
        fut = ex.submit(load_pair, first)
        for nxt in it:
            try:
                feat, ln = fut.result()
                wav_file, output_file = first
                tree = detector.infer_from_features(
                    feat, ln, threshold=args.threshold, min_length=args.min_length
                )
                write_result(output_file, wav_file, tree)
                processed += 1
                maybe_progress()
            except Exception as e:
                failed += 1
                print(f"    ✗ Error processing {first[0].name}: {e}", file=sys.stderr)
            first = nxt
            fut = ex.submit(load_pair, first)
        try:
            feat, ln = fut.result()
            wav_file, output_file = first
            tree = detector.infer_from_features(
                feat, ln, threshold=args.threshold, min_length=args.min_length
            )
            write_result(output_file, wav_file, tree)
            processed += 1
            maybe_progress()
        except Exception as e:
            failed += 1
            print(f"    ✗ Error processing {first[0].name}: {e}", file=sys.stderr)
        ex.shutdown(wait=True)
    else:
        for wav_file, output_file in pending:
            if args.verbose:
                print(f"  Processing {wav_file.name}...")
            try:
                tree = detector(
                    str(wav_file), threshold=args.threshold, min_length=args.min_length
                )
                write_result(output_file, wav_file, tree)
                processed += 1
                maybe_progress()
                if args.verbose:
                    print(f"    ✓ Saved to {output_file}")
            except Exception as e:
                failed += 1
                print(f"    ✗ Error processing {wav_file.name}: {e}", file=sys.stderr)
    
    print(f"\nSummary:")
    print(f"  Processed: {processed}")
    print(f"  Skipped: {skipped}")
    print(f"  Failed: {failed}")
    
    if failed > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()


