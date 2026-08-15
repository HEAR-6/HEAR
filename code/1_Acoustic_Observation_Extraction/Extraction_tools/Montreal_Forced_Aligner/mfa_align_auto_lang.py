#!/usr/bin/env python3
"""
Batch Montreal Forced Aligner (MFA) alignment from Whisper .lab transcripts.

Selects English or Mandarin MFA models per utterance based on CJK characters,
then runs MFA in language-specific batches. Output mirrors lab relative paths
under out_dir (.TextGrid + copied .wav for downstream wavelet / Sidon).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

LANG_MODELS: dict[str, tuple[str, str]] = {
    "en": ("english_us_mfa", "english_mfa"),
    "zh": ("mandarin_china_mfa", "mandarin_mfa"),
}

SPEAKER = "speaker"


def _safe_id(rel: Path) -> str:
    return str(rel.with_suffix("")).replace("\\", "/").replace("/", "__")


def detect_language(text: str) -> str:
    text = text.strip()
    if not text:
        return "en"
    if not CJK_RE.search(text):
        return "en"
    return "zh"


def resolve_wav(wav_root: Path, lab_path: Path, lab_root: Path) -> Path | None:
    rel = lab_path.relative_to(lab_root)
    candidates = [
        wav_root / rel.with_suffix(".wav"),
        wav_root / rel.parent / f"{lab_path.stem}.wav",
        wav_root / f"{lab_path.stem}.wav",
    ]
    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.exists():
            return cand

    matches = sorted(wav_root.rglob(f"{lab_path.stem}.wav"))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    for m in matches:
        try:
            if m.relative_to(wav_root).with_suffix(".lab") == rel:
                return m
        except ValueError:
            continue
    return matches[0]


def expected_outputs(out_dir: Path, rel_lab: Path) -> tuple[Path, Path]:
    rel = rel_lab.with_suffix("")
    return (
        out_dir / rel.with_suffix(".TextGrid"),
        out_dir / rel.with_suffix(".wav"),
    )


def run_mfa_batch(
    items: list[tuple[Path, Path, Path]],
    lang: str,
    jobs: int,
    single_speaker: bool,
    work_root: Path,
) -> None:
    if not items:
        return

    dict_name, acoustic_name = LANG_MODELS[lang]
    corpus_dir = work_root / "corpus" / lang / SPEAKER
    mfa_out = work_root / "mfa_out" / lang
    mfa_temp = work_root / "mfa_temp" / lang
    corpus_dir.mkdir(parents=True, exist_ok=True)
    mfa_temp.mkdir(parents=True, exist_ok=True)
    if mfa_out.exists():
        shutil.rmtree(mfa_out)
    mfa_out.mkdir(parents=True, exist_ok=True)

    id_map: dict[str, tuple[Path, Path, Path]] = {}
    for rel_lab, wav_path, lab_path in items:
        uid = _safe_id(rel_lab)
        id_map[uid] = (rel_lab, wav_path, lab_path)
        shutil.copy2(wav_path, corpus_dir / f"{uid}.wav")
        shutil.copy2(lab_path, corpus_dir / f"{uid}.lab")

    cmd = [
        "mfa",
        "align",
        str(corpus_dir),
        dict_name,
        acoustic_name,
        str(mfa_out),
        "--num_jobs",
        str(jobs),
        "--temporary_directory",
        str(mfa_temp),
        "--clean",
    ]
    if single_speaker:
        cmd.append("--single_speaker")

    print(f"[MFA:{lang}] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    tg_dir = mfa_out / SPEAKER
    if not tg_dir.is_dir():
        tg_dir = mfa_out

    for uid, (rel_lab, wav_path, _lab_path) in id_map.items():
        tg_src = tg_dir / f"{uid}.TextGrid"
        if not tg_src.exists():
            tg_candidates = list(mfa_out.rglob(f"{uid}.TextGrid"))
            tg_src = tg_candidates[0] if tg_candidates else tg_src

        tg_dst, wav_dst = expected_outputs(work_root / "final", rel_lab)
        tg_dst.parent.mkdir(parents=True, exist_ok=True)
        if tg_src.exists():
            shutil.copy2(tg_src, tg_dst)
        else:
            print(f"[WARN] Missing TextGrid for {rel_lab}", file=sys.stderr)
        shutil.copy2(wav_path, wav_dst)


def collect_jobs(
    lab_root: Path,
    wav_root: Path,
    out_dir: Path,
    skip_existing: bool,
) -> tuple[dict[str, list[tuple[Path, Path, Path]]], int, int]:
    by_lang: dict[str, list[tuple[Path, Path, Path]]] = defaultdict(list)
    skipped = 0
    missing_wav = 0

    lab_files = sorted(lab_root.rglob("*.lab"))
    if not lab_files:
        print(f"[ERROR] No .lab files under {lab_root}", file=sys.stderr)
        sys.exit(1)

    for lab_path in lab_files:
        rel_lab = lab_path.relative_to(lab_root)
        tg_dst, _wav_dst = expected_outputs(out_dir, rel_lab)
        if skip_existing and tg_dst.exists():
            skipped += 1
            continue

        text = lab_path.read_text(encoding="utf-8", errors="replace")
        wav_path = resolve_wav(wav_root, lab_path, lab_root)
        if wav_path is None:
            print(f"[WARN] No matching WAV for {lab_path}", file=sys.stderr)
            missing_wav += 1
            continue

        lang = detect_language(text)
        by_lang[lang].append((rel_lab, wav_path, lab_path))

    return by_lang, skipped, missing_wav


def finalize_outputs(work_final: Path, out_dir: Path) -> None:
    if not work_final.exists():
        return
    for src in work_final.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(work_final)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Align Whisper .lab transcripts with MFA (auto EN/ZH model selection)."
    )
    ap.add_argument("lab_root", type=Path, help="Root directory of Whisper .lab files")
    ap.add_argument("out_dir", type=Path, help="Output directory for .TextGrid and .wav")
    ap.add_argument("--wav-root", type=Path, required=True, help="Root directory of 16 kHz WAV files")
    ap.add_argument("--jobs", type=int, default=1, help="MFA --num_jobs")
    ap.add_argument("--skip-existing", action="store_true", help="Skip utterances with existing TextGrid")
    ap.add_argument(
        "--single-speaker",
        action="store_true",
        help="Pass --single_speaker to MFA (recommended for HEAR utterances)",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    lab_root = args.lab_root.resolve()
    out_dir = args.out_dir.resolve()
    wav_root = args.wav_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not lab_root.is_dir():
        print(f"[ERROR] lab_root not found: {lab_root}", file=sys.stderr)
        return 1
    if not wav_root.is_dir():
        print(f"[ERROR] wav_root not found: {wav_root}", file=sys.stderr)
        return 1

    by_lang, skipped, missing_wav = collect_jobs(
        lab_root, wav_root, out_dir, args.skip_existing
    )
    total = sum(len(v) for v in by_lang.values())
    print(
        f"[INFO] align={total} skipped={skipped} missing_wav={missing_wav} "
        f"en={len(by_lang.get('en', []))} zh={len(by_lang.get('zh', []))}",
        flush=True,
    )

    if total == 0:
        if skipped:
            print("[INFO] All utterances already aligned.")
            return 0
        return 1

    with tempfile.TemporaryDirectory(prefix="hear_mfa_") as tmp:
        work_root = Path(tmp)
        for lang, items in sorted(by_lang.items()):
            run_mfa_batch(items, lang, args.jobs, args.single_speaker, work_root)
        finalize_outputs(work_root / "final", out_dir)

    print(f"[INFO] Done. Outputs under {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
