#!/usr/bin/env python3
"""Cache one Stage-1 Hub model; run through the matching Conda environment."""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
WHISPER_REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
SIDON_REVISION = "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52"
SIDON_SSL_REVISION = "da985ba0987f70aaeb84a80f2851cfac8c697a7b"


def cache_whisper() -> None:
    from huggingface_hub import snapshot_download

    default = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "models/whisper-large-v3"
    target = Path(os.environ.get("WHISPER_MODEL_PATH", default)).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    revision = os.environ.get("WHISPER_MODEL_REVISION", WHISPER_REVISION)
    snapshot_download(
        "openai/whisper-large-v3", revision=revision, local_dir=target
    )
    print(f"[OK] Whisper Large-v3: {target}")


def cache_sidon() -> None:
    from huggingface_hub import hf_hub_download
    from transformers import SeamlessM4TFeatureExtractor

    repo = os.environ.get("SIDON_MODEL_REPO", "sarulab-speech/sidon-v0.1")
    revision = os.environ.get("SIDON_MODEL_REVISION", SIDON_REVISION)
    for filename in ("feature_extractor_cuda.pt", "decoder_cuda.pt"):
        print(
            f"[OK] Sidon: "
            f"{hf_hub_download(repo, filename=filename, revision=revision)}"
        )
    ssl_model = os.environ.get("SIDON_SSL_MODEL", "facebook/w2v-bert-2.0")
    ssl_revision = os.environ.get("SIDON_SSL_REVISION", SIDON_SSL_REVISION)
    SeamlessM4TFeatureExtractor.from_pretrained(
        ssl_model, revision=ssl_revision
    )
    print(f"[OK] Sidon SSL preprocessor: {ssl_model}")


def cache_yamnet() -> None:
    model_dir = (
        ROOT
        / "1_Acoustic_Observation_Extraction/Extraction_tools/YAMNet/models/yamnet"
    )
    cache_dir = (
        ROOT
        / "1_Acoustic_Observation_Extraction/Extraction_tools/YAMNet/.cache/tfhub"
    )
    os.environ["TFHUB_CACHE_DIR"] = str(cache_dir)
    import tensorflow_hub as hub

    class_map = model_dir / "yamnet_class_map.csv"
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not class_map.is_file():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/tensorflow/models/master/"
            "research/audioset/yamnet/yamnet_class_map.csv",
            class_map,
        )
    hub.load("https://tfhub.dev/google/yamnet/1")
    print(f"[OK] YAMNet and class map: {class_map}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("whisper", "sidon", "yamnet"))
    args = parser.parse_args()
    {"whisper": cache_whisper, "sidon": cache_sidon, "yamnet": cache_yamnet}[
        args.kind
    ]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
