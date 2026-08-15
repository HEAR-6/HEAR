#!/usr/bin/env python3
"""Batch Sidon speech restoration (sarulab-speech/sidon-v0.1) for HEAR pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torchaudio
import soundfile as sf
from huggingface_hub import hf_hub_download
from transformers import SeamlessM4TFeatureExtractor

SIDON_REPO = os.environ.get("SIDON_MODEL_REPO", "sarulab-speech/sidon-v0.1")
SSL_MODEL = os.environ.get("SIDON_SSL_MODEL", "facebook/w2v-bert-2.0")
CHUNK_SAMPLES = int(os.environ.get("SIDON_CHUNK_SAMPLES", str(16000 * 96)))
OUTPUT_SR = 48000


def _pick_device(requested: str) -> str:
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    return "cpu"


def _model_suffix(device: str) -> str:
    return "cuda" if device.startswith("cuda") else "cpu"


def load_models(device: str):
    suffix = _model_suffix(device)
    fe_path = hf_hub_download(SIDON_REPO, filename=f"feature_extractor_{suffix}.pt")
    dec_path = hf_hub_download(SIDON_REPO, filename=f"decoder_{suffix}.pt")
    fe = torch.jit.load(fe_path, map_location=device).to(device).eval()
    decoder = torch.jit.load(dec_path, map_location=device).to(device).eval()
    preprocessor = SeamlessM4TFeatureExtractor.from_pretrained(SSL_MODEL)
    return fe, decoder, preprocessor


@torch.inference_mode()
def restore_wav(
    wav_path: Path,
    fe,
    decoder,
    preprocessor: SeamlessM4TFeatureExtractor,
    device: str,
) -> torch.Tensor:
    # SoundFile keeps ordinary WAV I/O independent of TorchCodec, which recent
    # Torchaudio releases require for torchaudio.load/torchaudio.save.
    wav_np, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav_np.T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    peak = wav.abs().max().clamp(min=1e-8)
    wav = 0.9 * wav / peak
    target_n_samples = int(OUTPUT_SR / sr * wav.shape[-1])

    wav = torchaudio.functional.highpass_biquad(wav, sr, 50.0)
    wav_16k = torchaudio.functional.resample(wav, sr, 16000) if sr != 16000 else wav
    wav_16k = torch.nn.functional.pad(wav_16k, (0, 24000))

    dev = torch.device(device)
    restored_parts: list[torch.Tensor] = []
    feature_cache: torch.Tensor | None = None

    for chunk in wav_16k.view(-1).split(CHUNK_SAMPLES):
        if chunk.numel() < 400:
            continue
        inputs = preprocessor(
            torch.nn.functional.pad(chunk, (160, 160)),
            sampling_rate=16000,
            return_tensors="pt",
        )
        feature = fe(inputs["input_features"].to(dev))["last_hidden_state"]
        if feature_cache is not None:
            feature = torch.cat([feature_cache, feature], dim=1)
        out = decoder(feature.transpose(1, 2)).view(-1)[:-960]
        restored_parts.append(out.cpu())
        feature_cache = feature[:, -1:]

    if not restored_parts:
        raise RuntimeError(f"restoration produced no output for {wav_path}")

    restored = torch.cat(restored_parts, dim=0)[:target_n_samples]
    return restored.unsqueeze(0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sidon batch restoration for HEAR")
    ap.add_argument("input_dir", type=Path, help="Input WAV root (16 kHz recommended)")
    ap.add_argument("output_dir", type=Path, help="Output WAV root (48 kHz)")
    ap.add_argument("--temp-dir", type=Path, default=None, help="Temporary directory (reserved)")
    ap.add_argument("--device", default=os.environ.get("SIDON_DEVICE", "cuda"))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    input_root = args.input_dir.resolve()
    output_root = args.output_dir.resolve()
    if args.temp_dir:
        args.temp_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    if not input_root.is_dir():
        print(f"[ERROR] input_dir not found: {input_root}", file=sys.stderr)
        return 1

    wav_files = sorted(input_root.rglob("*.wav"))
    if not wav_files:
        print(f"[WARN] No .wav files under {input_root}")
        return 0

    device = _pick_device(args.device)
    print(f"[INFO] Sidon device={device} repo={SIDON_REPO} files={len(wav_files)}")
    fe, decoder, preprocessor = load_models(device)

    ok = skip = fail = 0
    for wav_path in wav_files:
        rel = wav_path.relative_to(input_root)
        out_path = output_root / rel
        if args.skip_existing and out_path.exists():
            skip += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            restored = restore_wav(wav_path, fe, decoder, preprocessor, device)
            sf.write(str(out_path), restored.squeeze(0).numpy(), OUTPUT_SR, subtype="PCM_16")
            ok += 1
            print(f"[OK] {rel}")
        except Exception as exc:
            fail += 1
            print(f"[FAIL] {rel}: {exc}", file=sys.stderr)

    print(f"[INFO] Sidon done: ok={ok} skip={skip} fail={fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
