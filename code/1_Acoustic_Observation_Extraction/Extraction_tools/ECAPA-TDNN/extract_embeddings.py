"""
Extract speaker embeddings from wav files using a trained ECAPA-TDNN model.

This script supports:
  - full-utterance embedding (one wav -> one embedding)
  - sliding-window / chunk embedding (one wav -> many embeddings, one per chunk)

Usage example (full utterance):

    python extract_embeddings.py \
        --model_path exps/pretrain.model \
        --wav_list   wav.scp \
        --out_path   embeddings.txt

Usage example (use a folder instead of wav_list):

    python extract_embeddings.py \
        --model_path exps/pretrain.model \
        --wav_dir    /path/to/wavs \
        --out_dir    /path/to/emb_txt

Usage example (chunk embeddings, 6.0s window, 3.0s hop):

    python extract_embeddings.py \
        --model_path exps/pretrain.model \
        --wav_list   wav.scp \
        --out_path   embeddings_chunks.txt \
        --segment_sec 6.0 \
        --hop_sec 3.0

The wav list file can be in either of the following formats:

    utt_id /absolute/or/relative/path/to/audio.wav
or
    /absolute/or/relative/path/to/audio.wav

In the second case, the utterance id will be derived from the wav file name
without extension.

Output (full utterance):

    utt_id e1 e2 ... eD

Output (chunk mode):

    utt_id start_sec end_sec e1 e2 ... eD

where e1..eD is the L2-normalized embedding vector.
"""

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Optional, TextIO, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from model import ECAPA_TDNN


def load_speaker_encoder(model_path: str, C: int, device: str) -> torch.nn.Module:
    """
    Load ECAPA-TDNN speaker encoder weights from a checkpoint saved by ECAPAModel.

    Note: ECAPAModel() hard-codes .cuda() in its constructor, so we load the
    encoder directly and filter checkpoint keys with prefix 'speaker_encoder.'.
    """
    state = torch.load(model_path, map_location=device)
    encoder = ECAPA_TDNN(C=C).to(device)
    enc_state = {
        k.replace("speaker_encoder.", "", 1): v
        for k, v in state.items()
        if k.startswith("speaker_encoder.")
    }
    missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
    if missing:
        raise RuntimeError(
            "Failed to load encoder weights; missing keys: " + ", ".join(missing[:10])
        )
    if unexpected:
        # Shouldn't happen, but keep it non-fatal with strict=False.
        pass
    encoder.eval()
    return encoder


def parse_wav_list(path: str):
    items = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 1:
                wav_path = parts[0]
                utt_id = os.path.splitext(os.path.basename(wav_path))[0]
            else:
                utt_id, wav_path = parts[0], parts[1]
            items.append((utt_id, wav_path))
    return items


def _iter_segments(
    audio: np.ndarray,
    sr: int,
    segment_sec: Optional[float],
    hop_sec: Optional[float],
    pad_last: bool,
) -> Iterable[Tuple[float, float, np.ndarray]]:
    """
    Yields (start_sec, end_sec, segment_audio) for either:
      - full utterance (segment_sec is None): one segment [0, dur]
      - sliding window: many segments
    """
    if segment_sec is None:
        dur = float(audio.shape[0]) / float(sr)
        yield 0.0, dur, audio
        return

    if hop_sec is None:
        hop_sec = segment_sec

    win = int(round(segment_sec * sr))
    hop = int(round(hop_sec * sr))
    if win <= 0 or hop <= 0:
        raise ValueError("segment_sec and hop_sec must be > 0")

    n = int(audio.shape[0])
    if n <= win:
        if pad_last and n < win:
            pad = np.zeros((win - n,), dtype=audio.dtype)
            seg = np.concatenate([audio, pad], axis=0)
            yield 0.0, float(win) / float(sr), seg
        else:
            dur = float(n) / float(sr)
            yield 0.0, dur, audio
        return

    start = 0
    while start + win <= n:
        end = start + win
        yield float(start) / float(sr), float(end) / float(sr), audio[start:end]
        start += hop

    if pad_last and start < n:
        seg = audio[start:n]
        pad = np.zeros((win - seg.shape[0],), dtype=audio.dtype)
        seg = np.concatenate([seg, pad], axis=0)
        yield float(start) / float(sr), float(start + win) / float(sr), seg


def extract_for_list(
    encoder: torch.nn.Module,
    wav_items: List[Tuple[str, str]],
    out_path: Optional[str],
    out_dir: Optional[str],
    file_suffix: str,
    device: str,
    segment_sec: Optional[float],
    hop_sec: Optional[float],
    pad_last: bool,
    with_times: bool,
):
    encoder.to(device)
    encoder.eval()

    if out_path is None and out_dir is None:
        raise ValueError("Either out_path or out_dir must be provided.")
    if out_path is not None and out_dir is not None:
        raise ValueError("Provide only one of out_path or out_dir, not both.")

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

    def _open_per_utt(utt_id_: str) -> TextIO:
        rel = utt_id_.replace("\\", "/")
        out_path = Path(out_dir).joinpath(*rel.split("/")).with_suffix(file_suffix)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return open(out_path, "w")

    with torch.no_grad():
        global_fout: Optional[TextIO] = None
        if out_path is not None:
            global_fout = open(out_path, "w")

        try:
            for utt_id, wav_path in wav_items:
                fout: TextIO
                if out_dir is not None:
                    fout = _open_per_utt(utt_id)
                else:
                    # mypy: ensured by validation above
                    fout = global_fout  # type: ignore[assignment]

                try:
                    audio, sr = sf.read(wav_path)
                    if audio.ndim > 1:
                        # Convert to mono if necessary
                        audio = np.mean(audio, axis=1)
                    if sr != 16000:
                        raise ValueError(
                            f"Expected 16kHz audio, but got {sr} for file {wav_path}"
                        )
                    for start_sec, end_sec, seg_audio in _iter_segments(
                        audio=audio,
                        sr=sr,
                        segment_sec=segment_sec,
                        hop_sec=hop_sec,
                        pad_last=pad_last,
                    ):
                        data = torch.FloatTensor(np.stack([seg_audio], axis=0)).to(device)
                        emb = encoder(data, aug=False)
                        emb = F.normalize(emb, p=2, dim=1)
                        emb_np = emb.squeeze(0).cpu().numpy()
                        emb_str = " ".join(f"{x:.6f}" for x in emb_np.tolist())

                        if segment_sec is None or not with_times:
                            # Full utterance OR user doesn't want timestamps.
                            fout.write(f"{utt_id} {emb_str}\n")
                        else:
                            fout.write(
                                f"{utt_id} {start_sec:.3f} {end_sec:.3f} {emb_str}\n"
                            )
                finally:
                    if out_dir is not None:
                        fout.close()
        finally:
            if global_fout is not None:
                global_fout.close()


def main():
    parser = argparse.ArgumentParser(
        description="Extract ECAPA-TDNN speaker embeddings to a txt file."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to a trained ECAPAModel checkpoint (e.g., exps/pretrain.model).",
    )
    parser.add_argument(
        "--wav_list",
        type=str,
        required=True,
        help="Text file with lines: 'utt_id wav_path' or 'wav_path'.",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default=None,
        help="Output txt file to store embeddings.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="If set, write one txt per utterance into this directory (file name = utt_id + suffix).",
    )
    parser.add_argument(
        "--file_suffix",
        type=str,
        default=".txt",
        help="Suffix for per-utterance output files when using --out_dir (default: .txt).",
    )
    parser.add_argument(
        "--C",
        type=int,
        default=1024,
        help="Channel size for the speaker encoder (must match training).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Computation device: 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--full_utterance",
        action="store_true",
        help="Extract one embedding per wav (disable sliding-window chunking).",
    )
    parser.add_argument(
        "--segment_sec",
        type=float,
        default=6.0,
        help="Chunk window length in seconds (default: 6.0). Ignored if --full_utterance is set.",
    )
    parser.add_argument(
        "--hop_sec",
        type=float,
        default=3.0,
        help="Hop size in seconds for chunk mode (default: 3.0). Ignored if --full_utterance is set.",
    )
    parser.add_argument(
        "--pad_last",
        action="store_true",
        help="In chunk mode, pad the last incomplete chunk with zeros so the tail is covered.",
    )
    parser.add_argument(
        "--with_times",
        action="store_true",
        help="In chunk mode, include start/end time (seconds) in each output line.",
    )

    args = parser.parse_args()

    wav_items = parse_wav_list(args.wav_list)

    encoder = load_speaker_encoder(model_path=args.model_path, C=args.C, device=args.device)

    segment_sec = None if args.full_utterance else args.segment_sec
    hop_sec = None if args.full_utterance else args.hop_sec

    # Sensible defaults in chunk mode
    pad_last = args.pad_last or (segment_sec is not None)
    with_times = args.with_times or (segment_sec is not None)

    extract_for_list(
        encoder=encoder,
        wav_items=wav_items,
        out_path=args.out_path,
        out_dir=args.out_dir,
        file_suffix=args.file_suffix,
        device=args.device,
        segment_sec=segment_sec,
        hop_sec=hop_sec,
        pad_last=pad_last,
        with_times=with_times,
    )


if __name__ == "__main__":
    main()


