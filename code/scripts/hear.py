#!/usr/bin/env python3
"""
HEAR unified entry point: run in the master `hear` environment; each stage auto-dispatches to the right Conda sub-environment.

Usage:
  conda activate hear
  python scripts/hear.py check
  python hear.py my_batch
  python scripts/hear.py evaluate --skip-existing
  python scripts/hear.py stage1 -- --skip-existing
  python scripts/hear.py stage2 -- --input-dir ... --output-dir ...
  python scripts/hear.py stage3
  python scripts/hear.py run hear-whisper python path/to/script.py --args
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MASTER_ENV = "hear"

STAGES: dict[str, tuple[str, Path, Path | None]] = {
    # name -> (conda_env, script, cwd)
    "stage1": (
        MASTER_ENV,
        ROOT / "1_Acoustic_Observation_Extraction" / "run_benchmark_pipeline.py",
        ROOT / "1_Acoustic_Observation_Extraction",
    ),
    "stage2": (
        MASTER_ENV,
        ROOT / "2_Rule-based_Evidence_Organization" / "run_evidence_organization.py",
        ROOT / "2_Rule-based_Evidence_Organization",
    ),
    "stage3": (
        "hear-audiollm",
        ROOT / "3_AudioLLM_Evaluation_with_Acoustic_Reasoning" / "run_transformers.py",
        ROOT / "3_AudioLLM_Evaluation_with_Acoustic_Reasoning",
    ),
}


def _current_conda_env() -> str | None:
    return os.environ.get("CONDA_DEFAULT_ENV")


def _load_config() -> None:
    """Load config.env through Bash so shell expansion has one source of truth."""
    config = ROOT / "config.env"
    if not config.is_file():
        return
    existing = set(os.environ)
    completed = subprocess.run(
        ["bash", "-c", 'set -a; source "$1"; env -0', "hear-config", str(config)],
        cwd=str(ROOT),
        capture_output=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Unable to load {config}: {detail}")
    for item in completed.stdout.split(b"\0"):
        if b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        decoded_key = key.decode(errors="replace")
        # Process-level overrides (for example CUDA_VISIBLE_DEVICES=4,5,6,7)
        # take precedence over machine defaults in config.env.
        if decoded_key not in existing:
            os.environ[decoded_key] = value.decode(errors="replace")


def _warn_if_not_master() -> None:
    cur = _current_conda_env()
    if cur and cur != MASTER_ENV:
        print(
            f"[WARN] Current Conda environment is [{cur}]; recommended: conda activate {MASTER_ENV}",
            file=sys.stderr,
        )


def _run_in_env(
    env: str,
    argv: list[str],
    *,
    cwd: Path | None = None,
) -> int:
    workdir = cwd or ROOT
    if _current_conda_env() == env:
        return subprocess.run(argv, cwd=str(workdir)).returncode
    if not shutil.which("conda"):
        print("[ERROR] conda not found; cannot switch to sub-environment.", file=sys.stderr)
        return 127
    return subprocess.run(
        ["conda", "run", "--no-capture-output", "-n", env, *argv],
        cwd=str(workdir),
    ).returncode


def cmd_check(args: argparse.Namespace) -> int:
    argv = [sys.executable, str(ROOT / "scripts" / "check_envs.py")]
    if args.stage:
        argv.extend(["--stage", str(args.stage)])
    return subprocess.run(argv, cwd=str(ROOT)).returncode


def cmd_stage(args: argparse.Namespace) -> int:
    env, script, cwd = STAGES[args.stage]
    if not script.exists():
        print(f"[ERROR] Script not found: {script}", file=sys.stderr)
        return 1
    if env == MASTER_ENV:
        _warn_if_not_master()
    return _run_in_env(env, ["python", str(script), *args.extra], cwd=cwd)


def cmd_run(args: argparse.Namespace) -> int:
    if not args.extra:
        print("[ERROR] run requires a command, e.g.: hear run hear-whisper python script.py", file=sys.stderr)
        return 2
    return _run_in_env(args.env, list(args.extra), cwd=Path(args.cwd) if args.cwd else ROOT)


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name}; check {ROOT / 'config.env'}")
    return value


@contextmanager
def _temporary_env(overrides: dict[str, str]):
    """Apply environment overrides for one pipeline step, then restore them."""
    previous = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _batch_layout(batch: str) -> dict[str, Path]:
    """Resolve and validate the simple one-directory-per-batch interface."""
    batch = batch.strip()
    if not batch or batch in {".", ".."} or "/" in batch or "\\" in batch:
        raise ValueError(
            "--batch must be one directory name, for example: --batch my_batch"
        )

    audio_root = Path(_required_env("DATASET_ROOT")).expanduser().resolve()
    text_root = Path(_required_env("TEXT_ROOT")).expanduser().resolve()
    pipeline_root = Path(_required_env("PIPELINE_OUT_DIR")).expanduser().resolve()
    evidence_root = Path(_required_env("EVIDENCE_ROOT")).expanduser().resolve()
    audio_dir = audio_root / batch
    text_dir = text_root / batch

    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Batch audio directory not found: {audio_dir}")
    if not text_dir.is_dir():
        raise FileNotFoundError(f"Batch text directory not found: {text_dir}")

    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
    audio_files = sorted(
        path
        for path in audio_dir.iterdir()
        if path.is_file() and path.suffix.lower() in audio_extensions
    )
    if not audio_files:
        raise FileNotFoundError(f"No supported audio files found in: {audio_dir}")

    nested_audio = sorted(
        path
        for path in audio_dir.rglob("*")
        if path.is_file()
        and path.parent != audio_dir
        and path.suffix.lower() in audio_extensions
    )
    if nested_audio:
        raise ValueError(
            f"Keep one batch flat; move nested audio directly under {audio_dir}. "
            f"First nested file: {nested_audio[0]}"
        )

    stems: dict[str, Path] = {}
    duplicates: list[str] = []
    for audio_path in audio_files:
        if audio_path.stem in stems:
            duplicates.append(audio_path.stem)
        stems[audio_path.stem] = audio_path
    if duplicates:
        raise ValueError(
            "Each sample needs a unique basename; duplicate audio basename(s): "
            + ", ".join(sorted(set(duplicates)))
        )

    missing_text = [stem for stem in sorted(stems) if not (text_dir / f"{stem}.txt").is_file()]
    if missing_text:
        preview = ", ".join(missing_text[:5])
        suffix = " ..." if len(missing_text) > 5 else ""
        raise FileNotFoundError(
            f"Missing matching .txt for {len(missing_text)} sample(s): {preview}{suffix}"
        )

    return {
        "audio_root": audio_root,
        "audio_dir": audio_dir,
        "text_root": text_root,
        "text_dir": text_dir,
        "stage1_dir": pipeline_root / batch,
        "stage1_json_dir": pipeline_root / batch / "input_for_model",
        "evidence_root": evidence_root,
        "evidence_dir": evidence_root / batch,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run the complete HEAR pipeline and stop immediately on a failed stage."""
    layout: dict[str, Path] | None = None
    if args.batch:
        try:
            layout = _batch_layout(args.batch)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        print(f"[HEAR] batch: {args.batch}")
        print(f"[HEAR] audio: {layout['audio_dir']}")
        print(f"[HEAR] text:  {layout['text_dir']}")

    if not args.skip_check:
        for stage in (1,):
            rc = cmd_check(argparse.Namespace(stage=stage))
            if rc:
                return rc

    stage1_extra = [
        "--dataset-root", str(layout["audio_dir"]) if layout else _required_env("DATASET_ROOT"),
        "--tools-config", _required_env("PIPELINE_TOOLS_CONFIG"),
        "--out-dir", str(layout["stage1_dir"]) if layout else _required_env("PIPELINE_OUT_DIR"),
        "--workers", str(args.workers),
        "--tool-parallelism", str(args.tool_parallelism),
        "--timeout-s", str(args.timeout_s),
        "--skip-env-check",
    ]
    if args.skip_existing:
        stage1_extra.append("--skip-existing")
    rc = cmd_stage(argparse.Namespace(stage="stage1", extra=stage1_extra))
    if rc or args.stop_after == 1:
        return rc

    if layout:
        stage2_env = {
            "RAW_OBSERVATION_ROOT": str(layout["stage1_json_dir"]),
            "EVIDENCE_ROOT": str(layout["evidence_dir"]),
        }
        with _temporary_env(stage2_env):
            rc = cmd_stage(argparse.Namespace(stage="stage2", extra=[]))
    else:
        rc = cmd_stage(argparse.Namespace(stage="stage2", extra=[]))
    if rc or args.stop_after == 2:
        return rc

    stage3_env = {}
    if layout:
        stage3_env = {
            "INPUT_ROOT": str(layout["evidence_root"]),
            "AUDIO_ROOT": str(layout["audio_root"]),
            "TEXT_ROOT": str(layout["text_root"]),
            "EVAL_SUBSETS": args.batch,
            "RUN_MANIFEST_NAME": f"run_manifest.{args.batch}.json",
        }
    with _temporary_env(stage3_env):
        if not args.skip_check:
            rc = cmd_check(argparse.Namespace(stage=3))
            if rc:
                return rc
        return cmd_stage(argparse.Namespace(stage="stage3", extra=[]))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="HEAR master entry (use after conda activate hear)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/hear.py check
  python hear.py my_batch
  python scripts/hear.py evaluate --skip-existing
  python scripts/hear.py stage1 -- --dataset-root ./data/audio --skip-existing
  python scripts/hear.py stage3
  python scripts/hear.py run hear-whisper python -c "import torch; print(torch.__version__)"
        """.strip(),
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Run scripts/check_envs.py")
    p_check.add_argument("--stage", type=int, choices=[1, 2, 3])
    p_check.set_defaults(func=cmd_check)

    for name in STAGES:
        p = sub.add_parser(name, help=f"Run stage {name[-1]} (auto-dispatch sub-environment)")
        p.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments for the stage script (prefix with --)")
        p.set_defaults(func=cmd_stage, stage=name)

    p_run = sub.add_parser("run", help="Run an arbitrary command in a sub-environment")
    p_run.add_argument("env", help="Sub Conda environment name, e.g. hear-whisper")
    p_run.add_argument("extra", nargs=argparse.REMAINDER, help="Command to execute")
    p_run.add_argument("--cwd", help="Working directory (default: project root)")
    p_run.set_defaults(func=cmd_run)

    p_evaluate = sub.add_parser("evaluate", help="Run Stage 1 -> 2 -> 3")
    p_evaluate.add_argument(
        "--batch",
        metavar="NAME",
        help=(
            "Evaluate only data/audio/NAME with matching data/target_text/NAME; "
            "intermediate files are isolated by batch"
        ),
    )
    p_evaluate.add_argument("--skip-existing", action="store_true", help="Reuse complete Stage-1 artifacts")
    p_evaluate.add_argument("--workers", type=int, default=1, help="Parallel files per Stage-1 tool")
    p_evaluate.add_argument("--tool-parallelism", type=int, default=1, help="Parallel Stage-1 branches")
    p_evaluate.add_argument("--timeout-s", type=int, default=72000, help="Per-command Stage-1 timeout")
    p_evaluate.add_argument("--stop-after", type=int, choices=[1, 2, 3], default=3)
    p_evaluate.add_argument("--skip-check", action="store_true", help="Skip preflight checks (debugging only)")
    p_evaluate.set_defaults(func=cmd_evaluate)

    _load_config()
    args = ap.parse_args()
    if getattr(args, "extra", None):
        while args.extra and args.extra[0] == "--":
            args.extra = args.extra[1:]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
