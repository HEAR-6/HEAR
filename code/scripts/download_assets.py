#!/usr/bin/env python3
"""Download the two fixed Stage-1 checkpoints and verify their SHA-256.

No access token is required: both artifacts are publicly hosted by their
original authors. Existing files are never silently replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    relative_path: str
    sha256: str


ASSETS = {
    "ecapa": Asset(
        name="ECAPA-TDNN pretrained checkpoint",
        url=(
            "https://raw.githubusercontent.com/TaoRuijie/ECAPA-TDNN/"
            "refs/heads/main/exps/pretrain.model"
        ),
        relative_path=(
            "1_Acoustic_Observation_Extraction/Extraction_tools/"
            "ECAPA-TDNN/exps/pretrain.model"
        ),
        sha256="a435faa17622a6bf99db8ec6fb51aafe41eb5396d3d1b837eed7e74af8c5d64f",
    ),
    "respiro": Asset(
        name="Respiro-en checkpoint",
        url=(
            "https://huggingface.co/DongYANG/Respiro-en/resolve/"
            "ea478afd15a27ec4f24598cb77dc8199a9bcf35e/"
            "respiro-en.pt?download=true"
        ),
        relative_path=(
            "1_Acoustic_Observation_Extraction/Extraction_tools/"
            "Respiro-en-main/respiro-en.pt"
        ),
        sha256="1f4a9b96f96645c480bf0e07b1e18cd68878ac0b4bb5dc920ad93f9b17df858a",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install(asset: Asset, *, verify_only: bool, force: bool) -> bool:
    target = ROOT / asset.relative_path
    if target.is_file():
        actual = sha256(target)
        if actual == asset.sha256:
            print(f"[OK] {asset.name}: {target}")
            return True
        if verify_only or not force:
            print(
                f"[FAIL] checksum mismatch: {target}\n"
                f"       expected {asset.sha256}\n"
                f"       actual   {actual}\n"
                "       rerun with --force to replace it",
                file=sys.stderr,
            )
            return False
    elif verify_only:
        print(f"[FAIL] missing: {target}", file=sys.stderr)
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.unlink(missing_ok=True)
    print(f"[download] {asset.name}\n           {asset.url}\n        -> {target}")
    request = urllib.request.Request(
        asset.url, headers={"User-Agent": "HEAR reproducibility installer"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as source, partial.open("wb") as dest:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                dest.write(block)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    actual = sha256(partial)
    if actual != asset.sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Checksum mismatch for {asset.name}: expected {asset.sha256}, got {actual}"
        )
    os.replace(partial, target)
    print(f"[OK] verified SHA-256 {actual}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        action="append",
        choices=sorted(ASSETS),
        help="Install only this asset (repeatable; default: all)",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    names = args.asset or list(ASSETS)
    try:
        ok = all(
            install(ASSETS[name], verify_only=args.verify_only, force=args.force)
            for name in names
        )
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
