#!/usr/bin/env python3
"""Strict preflight for HEAR environments, checkpoints, tools, and paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONDA = os.environ.get("CONDA_EXE") or shutil.which("conda") or "conda"

ENV_IMPORTS = {
    "hear-preprocess": "import imageio_ffmpeg,librosa,soundfile",
    "hear-whisper": "import torch,transformers,accelerate,soundfile; assert torch.cuda.is_available(), 'CUDA unavailable'",
    "hear-wavelet": "import librosa,pycwt,tgt,wavelet_prosody_toolkit",
    "hear-yamnet": "import tensorflow,tensorflow_hub,pandas,resampy",
    "hear-respiro": "import torch,torchaudio,librosa,intervaltree; assert torch.cuda.is_available(), 'CUDA unavailable'",
    "hear-sidon": "import torch,torchaudio,transformers,huggingface_hub; assert torch.cuda.is_available(), 'CUDA unavailable'",
    "hear-ecapa": "import torch,torchaudio,sklearn; assert torch.cuda.is_available(), 'CUDA unavailable'",
    "hear-audiollm": "import torch,transformers,qwen_omni_utils; assert torch.cuda.is_available(), 'CUDA unavailable'",
}

STAGE1_ENVS = [
    "hear-preprocess", "hear-whisper", "hear-aligner", "hear-wavelet",
    "hear-yamnet", "hear-respiro", "hear-sidon", "hear-ecapa",
]

ASSETS = {
    ROOT / "1_Acoustic_Observation_Extraction/Extraction_tools/ECAPA-TDNN/exps/pretrain.model":
        "a435faa17622a6bf99db8ec6fb51aafe41eb5396d3d1b837eed7e74af8c5d64f",
    ROOT / "1_Acoustic_Observation_Extraction/Extraction_tools/Respiro-en-main/respiro-en.pt":
        "1f4a9b96f96645c480bf0e07b1e18cd68878ac0b4bb5dc920ad93f9b17df858a",
}


def run(command: list[str], timeout: int = 180) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, env=env
        )
        return result.returncode, ((result.stdout or "") + (result.stderr or "")).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)


def load_config() -> None:
    config = ROOT / "config.env"
    if not config.is_file():
        return
    existing = set(os.environ)
    result = subprocess.run(
        ["bash", "-c", 'set -a; source "$1"; env -0', "hear-config", str(config)],
        cwd=ROOT,
        capture_output=True,
    )
    if result.returncode:
        return
    for item in result.stdout.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            decoded_key = key.decode(errors="replace")
            if decoded_key not in existing:
                os.environ[decoded_key] = value.decode(errors="replace")


def conda_envs() -> dict[str, Path]:
    rc, output = run([CONDA, "env", "list", "--json"])
    if rc:
        return {}
    return {Path(path).name: Path(path) for path in json.loads(output)["envs"]}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def visible_gpu_free_memory() -> list[tuple[int, int]]:
    """Return (physical GPU index, free MiB) for configured visible GPUs."""
    rc, output = run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=30,
    )
    if rc:
        return []
    available: dict[int, int] = {}
    for line in output.splitlines():
        try:
            index, free_mib = (int(part.strip()) for part in line.split(",", 1))
        except (TypeError, ValueError):
            continue
        available[index] = free_mib

    configured = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not configured:
        selected = sorted(available)
    else:
        selected = []
        for token in configured.split(","):
            token = token.strip()
            if token.isdigit() and int(token) in available:
                selected.append(int(token))
    return [(index, available[index]) for index in selected]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    load_config()
    stages = [args.stage] if args.stage else [1, 2, 3]
    results: list[tuple[bool, str]] = []

    def check(ok: bool, message: str) -> None:
        results.append((ok, message))
        print(f"[{'OK' if ok else 'FAIL'}] {message}")

    print("HEAR strict preflight")
    envs = conda_envs()
    check(bool(envs), f"Conda executable: {CONDA}")
    required = {"hear"}
    if 1 in stages:
        required.update(STAGE1_ENVS)
    if 3 in stages:
        required.add("hear-audiollm")

    for name in sorted(required):
        present = name in envs
        check(present, f"Conda environment {name}")
        if not present:
            continue
        rc, output = run([CONDA, "run", "-n", name, "python", "-m", "pip", "check"])
        check(rc == 0, f"{name}: dependency consistency" + (f" ({output[-200:]})" if rc else ""))
        expression = ENV_IMPORTS.get(name)
        if expression:
            rc, output = run([CONDA, "run", "-n", name, "python", "-c", expression])
            check(rc == 0, f"{name}: required imports/resources" + (f" ({output[-200:]})" if rc else ""))

    config = ROOT / "config.env"
    check(config.is_file(), f"Configuration file {config}")
    required_paths: list[tuple[str, bool]] = []
    if 1 in stages:
        required_paths += [("DATASET_ROOT", True), ("PIPELINE_OUT_DIR", True)]
    if 2 in stages:
        required_paths += [("RAW_OBSERVATION_ROOT", True), ("EVIDENCE_ROOT", True)]
    if 3 in stages:
        required_paths += [
            ("MODEL_PATH", True), ("INPUT_ROOT", True), ("AUDIO_ROOT", True),
            ("TEXT_ROOT", True), ("OUTPUT_ROOT", True),
        ]
    for key, must_be_dir in required_paths:
        value = os.environ.get(key, "").strip()
        path = Path(value).expanduser() if value else None
        ok = bool(path and (path.is_dir() if must_be_dir else path.exists()))
        check(ok, f"{key}: {path if path else 'not set'}")

    if 1 in stages:
        visible_memory = visible_gpu_free_memory()
        first_gpu_ok = bool(visible_memory and visible_memory[0][1] >= 8192)
        memory_summary = ", ".join(
            f"GPU {index}: {free_mib} MiB free"
            for index, free_mib in visible_memory
        ) or "no visible GPU memory information"
        check(
            first_gpu_ok,
            "first visible GPU has at least 8192 MiB free for Stage 1 "
            f"({memory_summary})",
        )

        for path, expected in ASSETS.items():
            ok = path.is_file() and digest(path) == expected
            check(ok, f"checkpoint SHA-256: {path.relative_to(ROOT)}")

        configured_praat = os.environ.get("PRAAT_EXECUTABLE", "").strip()
        praat = (
            Path(configured_praat).expanduser() if configured_praat else
            ROOT / "1_Acoustic_Observation_Extraction/Extraction_tools/Librosa_and_praat/praat_barren"
        )
        if not praat.is_file():
            found = shutil.which("praat")
            praat = Path(found) if found else praat
        rc, output = run([str(praat), "--version"], timeout=30) if praat.is_file() else (127, "")
        check(rc == 0, f"Praat executable: {praat}" + (f" ({output.splitlines()[0]})" if output else ""))

        ffmpeg = envs.get("hear-preprocess", Path()) / "bin/ffmpeg"
        check(ffmpeg.is_file(), f"FFmpeg executable: {ffmpeg}")

        whisper_default = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "models/whisper-large-v3"
        whisper = Path(os.environ.get("WHISPER_MODEL_PATH", whisper_default)).expanduser()
        check((whisper / "config.json").is_file(), f"Whisper Large-v3 checkpoint: {whisper}")

        yamnet_root = ROOT / "1_Acoustic_Observation_Extraction/Extraction_tools/YAMNet"
        class_map = yamnet_root / "models/yamnet/yamnet_class_map.csv"
        tfhub_cache = yamnet_root / ".cache/tfhub"
        check(class_map.is_file() and any(tfhub_cache.glob("*")), "YAMNet model cache and class map")

        sidon_check = (
            "from huggingface_hub import hf_hub_download; "
            "from transformers import SeamlessM4TFeatureExtractor; "
            "r='sarulab-speech/sidon-v0.1'; "
            "hf_hub_download(r,filename='feature_extractor_cuda.pt',local_files_only=True); "
            "hf_hub_download(r,filename='decoder_cuda.pt',local_files_only=True); "
            "SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0',local_files_only=True)"
        )
        rc, output = run([CONDA, "run", "-n", "hear-sidon", "python", "-c", sidon_check])
        check(rc == 0, "Sidon and W2V-BERT cached resources" + (f" ({output[-200:]})" if rc else ""))

        if "hear-aligner" in envs:
            for model_type, name in (
                ("acoustic", "english_mfa"), ("acoustic", "mandarin_mfa"),
            ):
                rc, _ = run([CONDA, "run", "-n", "hear-aligner", "mfa", "model", "inspect", model_type, name])
                check(rc == 0, f"MFA {model_type} model: {name}")
            # MFA 3.4.1 can raise internally on `model inspect dictionary`
            # even when the dictionary is installed and usable by `mfa align`.
            model_root = Path(
                os.environ.get(
                    "MFA_MODEL_ROOT",
                    Path.home() / "Documents/MFA/pretrained_models",
                )
            )
            for name in ("english_us_mfa", "mandarin_china_mfa"):
                path = model_root / "dictionary" / f"{name}.dict"
                check(path.is_file() and path.stat().st_size > 0, f"MFA dictionary model: {name}")

    if 2 in stages:
        stage2 = ROOT / "2_Rule-based_Evidence_Organization/run_evidence_organization.py"
        check(stage2.is_file(), f"Stage 2 entry: {stage2.name}")
    if 3 in stages:
        stage3 = ROOT / "3_AudioLLM_Evaluation_with_Acoustic_Reasoning/run_transformers.py"
        check(stage3.is_file(), f"Stage 3 entry: {stage3.name}")

    failed = sum(not ok for ok, _ in results)
    print(f"Preflight: {len(results) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
