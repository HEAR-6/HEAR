#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import csv
import datetime as _dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from audio_paths import audio_paths, configure_audio_paths
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

_MODULE_ROOT = Path(__file__).resolve().parent
_HEAR_ROOT = _MODULE_ROOT.parent
_DEFAULT_TOOLS_CONFIG = _MODULE_ROOT / "pipeline_tools.json"
_DEFAULT_OUT_DIR = _HEAR_ROOT / "data" / "pipeline_runs"
_DEFAULT_DATASET_ROOT = _HEAR_ROOT / "data" / "audio"


def _resolve_workdir(workdir: str, tools_config: Path) -> Path:
    """Resolve tool workdir; relative paths are anchored to the config file directory."""
    p = Path(os.path.expandvars(os.path.expanduser(workdir)))
    if not p.is_absolute():
        p = (tools_config.parent / p).resolve()
    return p


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_text_tail(p: Path, max_chars: int) -> str:
    try:
        data = p.read_text(errors="replace")
    except Exception:
        return ""
    if len(data) <= max_chars:
        return data
    return data[-max_chars:]


def _tail_str(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    return s[-max_chars:]


def _unlink_silent(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _read_text_file_tail(path: Path, max_chars: int) -> str:
    """Read only the last ~max_chars UTF-8 characters without loading the whole file."""
    if max_chars <= 0:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            # UTF-8 safe-ish: read last bytes then decode (may be slightly over max_chars).
            chunk = min(max(65536, max_chars * 4), size)
            f.seek(size - chunk)
            raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        return _tail_str(text, max_chars)
    except OSError:
        return ""


def _format_runtime(seconds: float) -> str:
    """Format runtime in seconds to human-readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def _load_meta_csv(meta_csv: Path) -> Dict[str, Dict[str, str]]:
    """Return mapping: basename -> row dict."""
    if not meta_csv.exists():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with meta_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # try common columns
            fname = (
                row.get("file")
                or row.get("filename")
                or row.get("path")
                or row.get("audio")
                or ""
            )
            if fname:
                out[Path(fname).name] = row
    return out


def _list_audio_files(dir_path: Path, recursive: bool) -> List[Path]:
    if not dir_path.exists():
        return []
    if recursive:
        it: Iterable[Path] = dir_path.rglob("*")
    else:
        it = dir_path.glob("*")
    files = []
    for p in it:
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return sorted(files)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _format_placeholders(obj: Any, mapping: Dict[str, str]) -> Any:
    """Recursively format strings in obj (dict/list/str)."""
    if isinstance(obj, str):
        return obj.format_map(mapping)
    if isinstance(obj, list):
        return [_format_placeholders(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _format_placeholders(v, mapping) for k, v in obj.items()}
    return obj


def _shlex_join(argv: Sequence[str]) -> str:
    # Python 3.8+ has shlex.join, but keep compatibility explicit.
    return " ".join(shlex.quote(a) for a in argv)


@dataclass
class RunnerSpec:
    type: str  # "conda" | "bash"
    env: Optional[str] = None  # for conda


def _build_shell_script(
    *,
    workdir: Path,
    runner: RunnerSpec,
    env_vars: Dict[str, str],
    cmd: str,
) -> str:
    # Always run in bash -lc so conda activation works.
    parts: List[str] = []
    # Use set -eo pipefail instead of set -euo pipefail
    # because -u exits on unset variables and conda activation scripts may reference unset vars (e.g. TERMINFO_DIRS)
    parts.append("set -eo pipefail")
    parts.append(f"cd {shlex.quote(str(workdir))}")

    # Export env vars (after cd, doesn't matter, but keeps consistent).
    for k, v in env_vars.items():
        # Note: v already formatted; we still shell-escape.
        parts.append(f"export {k}={shlex.quote(v)}")

    if runner.type == "conda":
        env = runner.env
        if not env:
            raise ValueError("runner.type=conda requires runner.env")
        # Resolve Conda before entering `bash -lc`.  On shared servers the login
        # shell may initialise a different site-wide Conda installation, which
        # makes identically named environments appear to lose their packages.
        conda_exe = os.environ.get("CONDA_EXE", "").strip() or shutil.which("conda")
        if not conda_exe:
            raise RuntimeError("conda executable not found in the parent process")
        env_proc = subprocess.run(
            [conda_exe, "env", "list", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        env_paths = json.loads(env_proc.stdout).get("envs", [])
        matches = [Path(p) for p in env_paths if Path(p).name == env]
        if not matches:
            raise RuntimeError(f"Conda environment not found: {env}")
        env_prefix = matches[0]
        if os.environ.get("HEAR_DEBUG_RUNNER", "").lower() in {"1", "true", "yes"}:
            parts.append(
                f"echo '[runner] conda={conda_exe} env={env} prefix={env_prefix}'"
            )
            cmd = (
                "echo '[runner] python:'; command -v python; "
                "python -c 'import sys; print(\"[runner] executable=\" + sys.executable)'; "
                + cmd
            )
        # Prepend the resolved prefix directly.  Calling `conda run` from an
        # already active master environment can retain the master's Python on
        # some shared-server Conda configurations.
        parts.append(f"export PATH={shlex.quote(str(env_prefix / 'bin'))}:\"$PATH\"")
        parts.append(f"export CONDA_PREFIX={shlex.quote(str(env_prefix))}")
        parts.append(f"export CONDA_DEFAULT_ENV={shlex.quote(env)}")
        parts.append("export PYTHONNOUSERSITE=1")
        parts.append(
            f"export LD_LIBRARY_PATH={shlex.quote(str(env_prefix / 'lib'))}:\"${{LD_LIBRARY_PATH:-}}\""
        )
        parts.append(cmd)
    elif runner.type == "bash":
        parts.append(cmd)
    else:
        raise ValueError(f"Unsupported runner.type: {runner.type}")

    return "\n".join(parts)


def _run_one(
    *,
    shell_script: str,
    timeout_s: Optional[int],
    stdout_tail_chars: int,
    stderr_tail_chars: int,
    output_dir: Optional[Path] = None,
    quiet: bool = False,
    stream_to_terminal: bool = True,
) -> Tuple[int, float, str, str, str, str]:
    """
    Run a shell script; stream combined stdout+stderr to the terminal while it runs,
    and still persist to a temp file so we only read a tail for the report (no huge RAM).

    Returns: (returncode, elapsed, stdout_full, stderr_full, stdout_tail, stderr_tail)
    """
    do_stream = stream_to_terminal and (not quiet)
    t0 = time.time()
    max_tail = max(int(stdout_tail_chars), int(stderr_tail_chars), 1)
    fd, tmp_name = tempfile.mkstemp(prefix="bm_pipeline_", suffix=".log")
    os.close(fd)
    tmp_path = Path(tmp_name)
    rc = 1
    proc: Optional[subprocess.Popen] = None

    def _pump_stdout() -> None:
        if proc is None or proc.stdout is None:
            return
        try:
            with open(tmp_path, "ab") as logf:
                while True:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    logf.write(chunk)
                    if do_stream:
                        try:
                            sys.stdout.buffer.write(chunk)
                            sys.stdout.buffer.flush()
                        except BrokenPipeError:
                            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    try:
        proc = subprocess.Popen(
            ["bash", "-lc", shell_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        pump = threading.Thread(target=_pump_stdout, name="pipeline_log_pump", daemon=True)
        pump.start()
        wt = timeout_s if timeout_s and timeout_s > 0 else None
        try:
            rc = int(proc.wait(timeout=wt))
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=120)
            except Exception:
                pass
            rc = 124
        pump.join(timeout=300)
    except Exception as e:
        elapsed = time.time() - t0
        error_msg = f"Error running command: {e}"
        _unlink_silent(tmp_path)
        return (1, elapsed, "", error_msg, "", error_msg)

    elapsed = time.time() - t0
    combined_tail = _read_text_file_tail(tmp_path, max_tail)
    _unlink_silent(tmp_path)
    return (rc, elapsed, "", "", combined_tail, combined_tail)


def _resolve_artifacts(patterns: List[str]) -> List[str]:
    # patterns are absolute or relative globs; return existing matches (as strings).
    out: List[str] = []
    for pat in patterns:
        # Expand user and vars (best-effort) then glob.
        pat2 = os.path.expandvars(os.path.expanduser(pat))
        # If no glob magic, just check exists.
        if not any(ch in pat2 for ch in ["*", "?", "["]):
            p = Path(pat2)
            if p.exists():
                out.append(str(p))
            continue
        # Glob via pathlib on a base dir when possible.
        p = Path(pat2)
        base = p
        while base.name and any(ch in base.name for ch in ["*", "?", "["]):
            base = base.parent
        if not base.exists():
            continue
        rel = str(p).replace(str(base), "").lstrip(os.sep)
        for m in base.glob(rel):
            if m.exists():
                out.append(str(m))
    # De-dup keep order.
    seen = set()
    dedup: List[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def _check_artifacts_exist(artifact_patterns: List[str], mapping: Dict[str, str]) -> bool:
    """Check if all artifacts already exist."""
    if not artifact_patterns:
        return False
    formatted_patterns = _format_placeholders(artifact_patterns, mapping)
    resolved = _resolve_artifacts([str(x) for x in formatted_patterns])
    # All patterns should resolve to at least one existing file
    return len(resolved) >= len(formatted_patterns)


def _is_simple_value(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool)) or v is None


def _round_float(v: Any) -> Any:
    """Round float values to 3 decimal places."""
    if isinstance(v, float):
        # Round to 3 decimal places, but avoid unnecessary trailing zeros
        rounded = round(v, 3)
        # If it's effectively an integer, return as float to maintain type
        if abs(rounded - round(rounded)) < 1e-10:
            return float(round(rounded))
        return rounded
    return v


def _is_simple_object(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    return all(_is_simple_value(v) for v in obj.values())


def _json_dumps_compact(obj: Any, indent: int = 2) -> str:
    """
    Pretty-print JSON similar to json.dumps(indent=2), but keep simple objects
    (no nested dict/list) on a single line, so arrays like "top5" look like:

      "top5": [
        {"class": "...", "score": 0.9, "index": 0},
        ...
      ]
    """

    def _dump(o: Any, level: int) -> str:
        space = " " * level
        if isinstance(o, dict):
            if not o:
                return "{}"
            items = list(o.items())
            parts: List[str] = []
            parts.append("{")
            i = 0
            n = len(items)
            while i < n:
                k, v = items[i]
                key_str = json.dumps(k, ensure_ascii=False)
                # Pack consecutive simple fields on one line (e.g. text/start/end)
                if _is_simple_value(v):
                    kv_parts: List[str] = []
                    # Put current and following simple values on one line
                    while i < n and _is_simple_value(items[i][1]):
                        k2, v2 = items[i]
                        k2_str = json.dumps(k2, ensure_ascii=False)
                        v2_rounded = _round_float(v2)
                        v2_str = json.dumps(v2_rounded, ensure_ascii=False)
                        kv_parts.append(f"{k2_str}: {v2_str}")
                        i += 1
                    # Trailing comma if more fields follow
                    comma = "," if i < n else ""
                    parts.append(
                        f"\n{' ' * (level + indent)}" + ", ".join(kv_parts) + comma
                    )
                # Simple objects like prosody on one line: "prosody": {"stress": ..., "boundary_score": ...}
                elif isinstance(v, dict) and _is_simple_object(v):
                    inner_parts: List[str] = []
                    for k2, v2 in v.items():
                        k2_str = json.dumps(k2, ensure_ascii=False)
                        v2_rounded = _round_float(v2)
                        v2_str = json.dumps(v2_rounded, ensure_ascii=False)
                        inner_parts.append(f"{k2_str}: {v2_str}")
                    inner_str = "{ " + ", ".join(inner_parts) + " }"
                    comma = "," if i < n - 1 else ""
                    parts.append(
                        f"\n{' ' * (level + indent)}{key_str}: {inner_str}{comma}"
                    )
                    i += 1
                else:
                    val_str = _dump(v, level + indent)
                    comma = "," if i < n - 1 else ""
                    parts.append(
                        f"\n{' ' * (level + indent)}{key_str}: {val_str}{comma}"
                    )
                    i += 1
            parts.append(f"\n{space}" + "}")
            return "".join(parts)

        if isinstance(o, list):
            if not o:
                return "[]"
            # If this is a list of simple dicts, render each dict on one line.
            if o and all(_is_simple_object(x) for x in o):
                lines: List[str] = []
                for idx, item in enumerate(o):
                    kv_parts: List[str] = []
                    for k, v in item.items():
                        k_str = json.dumps(k, ensure_ascii=False)
                        v_rounded = _round_float(v)
                        v_str = json.dumps(v_rounded, ensure_ascii=False)
                        kv_parts.append(f"{k_str}: {v_str}")
                    line = "{" + ", ".join(kv_parts) + "}"
                    lines.append(f"{' ' * (level + indent)}{line}")
                inner = ",\n".join(lines)
                return "[\n" + inner + f"\n{space}]"

            # General list: one element per line, recursively formatted.
            parts = ["["]
            for idx, item in enumerate(o):
                if idx > 0:
                    parts.append(",")
                item_str = _dump(item, level + indent)
                if "\n" in item_str:
                    parts.append(f"\n{' ' * (level + indent)}{item_str}")
                else:
                    parts.append(f"\n{' ' * (level + indent)}{item_str}")
            parts.append(f"\n{space}]")
            return "".join(parts)

        # Primitive
        o_rounded = _round_float(o)
        return json.dumps(o_rounded, ensure_ascii=False)

    return _dump(obj, 0)


def _safe_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _search_float(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return None
    return _safe_float(m.group(1))


def _get_audio_duration_seconds(wav_path: Path) -> Optional[float]:
    if not wav_path.exists():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
        if rate:
            return frames / float(rate)
    except Exception:
        return None
    return None


def _parse_breath_intervals_file(path: Path) -> Optional[Dict[str, Any]]:
    """Parse Respiro breath intervals txt into our JSON structure."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    threshold: Optional[float] = None
    min_length_ms: Optional[float] = None
    intervals: List[Dict[str, float]] = []
    for line in text:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Threshold:"):
            # Example: "Threshold: 0.064, Min length: 20 ms"
            m = re.search(r"Threshold:\s*([0-9.]+)", line)
            if m:
                threshold = _safe_float(m.group(1))
            m2 = re.search(r"Min length:\s*([0-9.]+)\s*ms", line)
            if m2:
                min_length_ms = _safe_float(m2.group(1))
            continue
        if line.startswith("Segment"):
            # Example: "Segment 1: 2.88s - 3.41s (duration: 0.53s)"
            m = re.search(
                r"Segment\s+\d+:\s*([0-9.]+)s\s*-\s*([0-9.]+)s\s*\(duration:\s*([0-9.]+)s\)",
                line,
            )
            if m:
                start = _safe_float(m.group(1))
                end = _safe_float(m.group(2))
                dur = _safe_float(m.group(3))
                if start is not None and end is not None and dur is not None:
                    intervals.append({"start": start, "end": end, "duration": dur})
    if threshold is None and min_length_ms is None and not intervals:
        return None
    return {
        "threshold": threshold,
        "min_length_ms": min_length_ms,
        "intervals": intervals,
    }


def _parse_yamnet_frame_csv(path: Path) -> Optional[Dict[str, Any]]:
    """Parse YAMNet frame-level CSV into JSON structure."""
    if not path.exists():
        return None
    frames: List[Dict[str, Any]] = []
    frame_interval_sec: Optional[float] = None
    prev_time: Optional[float] = None
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    frame_idx = int(row.get("frame", "0"))
                    time_sec = float(row.get("time_sec", "0") or 0.0)
                except ValueError:
                    continue
                if prev_time is not None and frame_interval_sec is None:
                    frame_interval_sec = time_sec - prev_time
                prev_time = time_sec
                top5: List[Dict[str, Any]] = []
                for k in range(1, 6):
                    cls_key = f"top{k}_class"
                    score_key = f"top{k}_score"
                    idx_key = f"top{k}_index"
                    cls = row.get(cls_key)
                    score = row.get(score_key)
                    idx = row.get(idx_key)
                    if not cls:
                        continue
                    top5.append(
                        {
                            "class": cls,
                            "score": _safe_float(score) or 0.0,
                            "index": int(idx) if idx not in (None, "") else 0,
                        }
                    )
                frames.append(
                    {
                        "frame": frame_idx,
                        "time_sec": time_sec,
                        "top5": top5,
                    }
                )
    except Exception:
        return None
    if not frames:
        return None
    if frame_interval_sec is None and len(frames) > 1:
        frame_interval_sec = frames[1]["time_sec"] - frames[0]["time_sec"]
    if frame_interval_sec is None:
        frame_interval_sec = 0.0
    return {
        "source": "yamnet_frame_level",
        "frame_interval_sec": frame_interval_sec,
        "frames": frames,
    }


def _parse_wavelet_prom(path: Path) -> List[Dict[str, Any]]:
    """Parse Wavelet prosody .prom file into alignment.words entries (no phones)."""
    if not path.exists():
        return []
    words: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        # Expected: file_id, start, end, word, stress, boundary_score
        if len(parts) < 6:
            continue
        _, start_s, end_s, word, stress_s, boundary_s = parts[:6]
        if not word or word == "<eps>":
            continue
        start = _safe_float(start_s)
        end = _safe_float(end_s)
        stress = _safe_float(stress_s)
        boundary = _safe_float(boundary_s)
        if start is None or end is None:
            continue
        prosody: Dict[str, Any] = {}
        if stress is not None:
            prosody["stress"] = stress
        if boundary is not None:
            prosody["boundary_score"] = boundary
        word_entry: Dict[str, Any] = {
            "text": word,
            "start": start,
            "end": end,
        }
        if prosody:
            word_entry["prosody"] = prosody
        words.append(word_entry)
    return words


def _parse_speaker_stability(path: Path) -> Optional[Dict[str, Any]]:
    """Parse ECAPA speaker stability metrics from *_similarity.txt."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    metrics: Dict[str, Any] = {}
    
    for line in text:
        line = line.strip()
        if not line or "=" not in line or line.startswith("#"):
            continue
        left, right = line.split("=", 1)
        key = left.strip()
        val = right.strip()
        
        if key == "num_segments":
            try:
                metrics["num_segments"] = int(val)
            except ValueError:
                continue
        elif key == "adjacent_similarities":
            # Parse list format: [0.95, 0.92, 0.98, ...]
            try:
                # Use ast.literal_eval to safely parse the list
                similarities_list = ast.literal_eval(val)
                if isinstance(similarities_list, list):
                    metrics["adjacent_similarities"] = similarities_list
            except (ValueError, SyntaxError):
                # Fallback: try to parse manually if ast.literal_eval fails
                # Remove brackets and split by comma
                val_clean = val.strip("[]")
                if val_clean:
                    try:
                        similarities_list = [float(x.strip()) for x in val_clean.split(",")]
                        metrics["adjacent_similarities"] = similarities_list
                    except ValueError:
                        continue
    
    if not metrics:
        return None
    return metrics


def _parse_sense_of_environment_md(path: Path) -> Optional[Dict[str, Any]]:
    """Parse Sense_of_environment markdown report into acoustic_features."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")

    # Librosa features
    rms = _search_float(r"RMS\s*\(root mean square\)\s*\|\s*([0-9.]+)", text)
    zcr = _search_float(r"ZCR\s*\(zero crossing rate\)\s*\|\s*([0-9.]+)", text)
    spectral_centroid = _search_float(r"Spectral centroid\s*\|\s*([0-9.]+)", text)
    spectral_rolloff = _search_float(r"Spectral rolloff\s*\|\s*([0-9.]+)", text)

    mfcc_coeffs: List[Dict[str, Any]] = []
    for m in re.finditer(
        r"\|\s*MFCC\s+(\d+)\s*\|\s*([\-0-9.]+)\s*\|\s*([\-0-9.]+)\s*\|", text
    ):
        idx = int(m.group(1))
        mean = _safe_float(m.group(2))
        std = _safe_float(m.group(3))
        if mean is None or std is None:
            continue
        mfcc_coeffs.append({"index": idx, "mean": mean, "std": std})
    mfcc_coeffs.sort(key=lambda x: x["index"])

    librosa_block: Dict[str, Any] = {
        "rt60_seconds": None,
        "time_domain": {},
        "frequency_domain": {},
        "mfcc": {"coefficients": mfcc_coeffs},
    }
    if rms is not None:
        librosa_block["time_domain"]["rms"] = rms
    if zcr is not None:
        librosa_block["time_domain"]["zcr"] = zcr
    if spectral_centroid is not None:
        librosa_block["frequency_domain"]["spectral_centroid_hz"] = spectral_centroid
    if spectral_rolloff is not None:
        librosa_block["frequency_domain"]["spectral_rolloff_hz"] = spectral_rolloff

    # Praat features
    jitter_local = _search_float(r"Jitter\s*\(local\)\s*\|\s*([0-9.]+)\s*%", text)
    jitter_rap = _search_float(r"Jitter\s*\(rap\)\s*\|\s*([0-9.]+)\s*%", text)
    jitter_ppq5 = _search_float(r"Jitter\s*\(ppq5\)\s*\|\s*([0-9.]+)\s*%", text)

    shimmer_local = _search_float(
        r"Shimmer\s*\(local\)\s*\|\s*([0-9.]+)\s*%", text
    )
    shimmer_local_db = _search_float(
        r"Shimmer\s*\(local, dB\)\s*\|\s*([0-9.]+)", text
    )
    shimmer_apq3 = _search_float(r"Shimmer\s*\(apq3\)\s*\|\s*([0-9.]+)\s*%", text)

    hnr_mean = _search_float(r"HNR\s*\(mean\)\s*\|\s*([0-9.]+)", text)

    f0_mean = _search_float(r"Mean pitch\s*\|\s*([0-9.]+)", text)
    f0_std = _search_float(r"Pitch std dev\s*\|\s*([0-9.]+)", text)
    f0_min = _search_float(r"Min pitch\s*\|\s*([0-9.]+)", text)
    f0_max = _safe_float(
        re.search(r"Max pitch\s*\|\s*([0-9.]+)", text).group(1)
    ) if re.search(r"Max pitch\s*\|\s*([0-9.]+)", text) else None

    f1 = _search_float(r"Formant 1 \(F1\)\s*\|\s*([0-9.]+)", text)
    f2 = _search_float(r"Formant 2 \(F2\)\s*\|\s*([0-9.]+)", text)
    f3 = _search_float(r"Formant 3 \(F3\)\s*\|\s*([0-9.]+)", text)

    praat_block: Dict[str, Any] = {
        "jitter": {},
        "shimmer": {},
        "hnr_db": hnr_mean,
        "fundamental_frequency": {},
        "formants": {},
    }
    if jitter_local is not None:
        praat_block["jitter"]["local_percent"] = jitter_local
    if jitter_rap is not None:
        praat_block["jitter"]["rap_percent"] = jitter_rap
    if jitter_ppq5 is not None:
        praat_block["jitter"]["ppq5_percent"] = jitter_ppq5

    if shimmer_local is not None:
        praat_block["shimmer"]["local_percent"] = shimmer_local
    if shimmer_local_db is not None:
        praat_block["shimmer"]["local_db"] = shimmer_local_db
    if shimmer_apq3 is not None:
        praat_block["shimmer"]["apq3_percent"] = shimmer_apq3

    ff = praat_block["fundamental_frequency"]
    if f0_mean is not None:
        ff["mean_hz"] = f0_mean
    if f0_std is not None:
        ff["std_hz"] = f0_std
    if f0_min is not None:
        ff["min_hz"] = f0_min
    if f0_max is not None:
        ff["max_hz"] = f0_max

    formants_block = praat_block["formants"]
    if f1 is not None:
        formants_block["f1_hz"] = f1
    if f2 is not None:
        formants_block["f2_hz"] = f2
    if f3 is not None:
        formants_block["f3_hz"] = f3

    return {
        "librosa": librosa_block,
        "praat": praat_block,
    }


def _audio_rel_stem_for_features(audio_path: Path, dataset_root: Path, split: str, run_root: Path) -> str:
    """Path under split without extension, e.g. p225/foo for nested uploads (mirrors dataset layout)."""
    bases = [dataset_root / split, audio_paths(run_root)["audio_16k_root"] / split]
    for base in bases:
        # Keep relative IDs of symlink input views; target names may differ.
        try:
            rel = audio_path.absolute().relative_to(base.absolute())
            return str(rel.with_suffix("")).replace("\\", "/")
        except ValueError:
            continue
    return audio_path.stem


def _build_one_json(
    *,
    audio_path: Path,
    split: str,
    run_root: Path,
    dataset_root: Path,
) -> Optional[Dict[str, Any]]:
    """Build JSON for a single audio file. Returns None if no data."""
    stem = _audio_rel_stem_for_features(audio_path, dataset_root, split, run_root)
    parts = stem.split("/")
    leaf = parts[-1]
    subdirs = Path(*parts[:-1]) if len(parts) > 1 else Path()

    def _pick_existing(*candidates: Path) -> Path:
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]

    # Paths to artifacts for this audio.
    # Nested layout: <tool>/<split>/<subdirs>/<leaf>.<ext> (same as resampled tree).
    # Flat layout (common with batch_splits / merged jobs): dataset has audio_machine/foo.wav but
    # tools write resample_to_16k/foo.wav with no audio_machine/ segment — try <leaf> at tool root last.
    resampled_wav = _pick_existing(
        audio_paths(run_root)["audio_16k_root"] / split / subdirs / f"{leaf}.wav",
        audio_paths(run_root)["audio_16k_root"] / split / f"{stem}.wav",
        audio_paths(run_root)["audio_16k_root"] / f"{stem}.wav",
        audio_paths(run_root)["audio_16k_root"] / f"{leaf}.wav",
    )
    whisper_lab = _pick_existing(
        run_root / "whisper_transcribe_lab" / split / subdirs / f"{leaf}.lab",
        run_root / "whisper_transcribe_lab" / split / f"{stem}.lab",
        run_root / "whisper_transcribe_lab" / f"{stem}.lab",
        run_root / "whisper_transcribe_lab" / f"{leaf}.lab",
    )
    wavelet_prom = _pick_existing(
        run_root / "wavelet" / split / subdirs / f"{leaf}.prom",
        run_root / "wavelet" / split / f"{stem}.prom",
        run_root / "wavelet" / f"{stem}.prom",
        run_root / "wavelet" / f"{leaf}.prom",
    )
    breath_txt = _pick_existing(
        run_root / "respiro_breath_detection" / split / subdirs / f"{leaf}_breath_intervals.txt",
        run_root / "respiro_breath_detection" / split / f"{stem}_breath_intervals.txt",
        run_root / "respiro_breath_detection" / f"{stem}_breath_intervals.txt",
        run_root / "respiro_breath_detection" / f"{leaf}_breath_intervals.txt",
    )
    yamnet_csv = _pick_existing(
        run_root / "yamnet_frame_level" / split / subdirs / f"{leaf}_frame_results.csv",
        run_root / "yamnet_frame_level" / split / f"{stem}_frame_results.csv",
        run_root / "yamnet_frame_level" / f"{stem}_frame_results.csv",
        run_root / "yamnet_frame_level" / f"{leaf}_frame_results.csv",
    )
    sense_md = _pick_existing(
        run_root / "sense_of_environment" / split / subdirs / f"{leaf}_analysis.md",
        run_root / "sense_of_environment" / split / f"{stem}_analysis.md",
        run_root / "sense_of_environment" / f"{stem}_analysis.md",
        run_root / "sense_of_environment" / f"{leaf}_analysis.md",
    )
    ecapa_txt = _pick_existing(
        run_root / "speaker_stability_ecapa" / split / subdirs / f"{leaf}_similarity.txt",
        run_root / "speaker_stability_ecapa" / split / f"{stem}_similarity.txt",
        run_root / "speaker_stability_ecapa" / f"{stem}_similarity.txt",
        run_root / "speaker_stability_ecapa" / f"{leaf}_similarity.txt",
    )
    
    data: Dict[str, Any] = {}
    
    # Duration from resampled WAV
    duration = _get_audio_duration_seconds(resampled_wav)
    if duration is not None:
        # Keep one decimal like 15.0
        data["duration"] = round(duration, 3 if duration < 10 else 1)
    
    # Transcription from Whisper lab
    if whisper_lab.exists():
        try:
            t_text = whisper_lab.read_text(encoding="utf-8", errors="replace").strip()
            if t_text:
                data["transcription"] = {"text": t_text}
        except Exception:
            pass
    
    # Alignment words from Wavelet prosody (no phones)
    words = _parse_wavelet_prom(wavelet_prom)
    if words:
        data["alignment"] = {"words": words}
    
    # Breath detection from Respiro
    breath = _parse_breath_intervals_file(breath_txt)
    if breath is not None:
        data["breath_detection"] = breath
    
    # Audio classification from YAMNet
    ac = _parse_yamnet_frame_csv(yamnet_csv)
    if ac is not None:
        data["audio_classification"] = ac
    
    # Speaker stability from ECAPA
    sp = _parse_speaker_stability(ecapa_txt)
    if sp is not None:
        data["speaker_stability_ecapa"] = sp
    
    # Acoustic features from Sense_of_environment
    af = _parse_sense_of_environment_md(sense_md)
    if af is not None:
        data["acoustic_features"] = af
    
    if not data:
        return None
    
    return {"stem": stem, "split": split, "data": data}


def _input_for_model_source_files(
    run_root: Path,
    split_files: Dict[str, List[Path]],
) -> Tuple[Dict[str, List[Path]], str]:
    """
    Prefer resample_to_16k outputs as the canonical file list for input_for_model.
    Batch tools process whole directories and are not limited by --max-files; using
    resampled wavs keeps JSON aggregation aligned with actual tool outputs.
    """
    resampled = _list_audio_files(audio_paths(run_root)["audio_16k_root"], True)
    if resampled:
        return {"": resampled}, "resample_to_16k"
    return split_files, "dataset_scan"


def _build_input_for_model_jsons(
    *,
    run_root: Path,
    dataset_root: Path,
    splits: Sequence[str],
    split_files: Dict[str, List[Path]],
    workers: int = 1,
) -> None:
    """
    For each audio file, aggregate tool outputs into a single JSON under
    {run_root}/input_for_model, following the structure of 1_humanlike100.json.
    """
    # Collect all tasks
    tasks = []
    for split in splits:
        files = split_files.get(split, [])
        for audio_path in files:
            tasks.append((audio_path, split))
    
    if not tasks:
        return
    
    # Process tasks sequentially or in parallel
    if workers == 1:
        # Sequential processing
        for audio_path, split in tasks:
            result = _build_one_json(
                audio_path=audio_path, split=split, run_root=run_root, dataset_root=dataset_root
            )
            if result is None:
                continue
            
            stem = result["stem"]
            split = result["split"]
            data = result["data"]
            
            # Keep relative subdirectory structure under input_for_model.
            out_split_dir = run_root / "input_for_model" / split
            out_path = out_split_dir.joinpath(*stem.split("/")).with_suffix(".json")
            _ensure_dir(out_path.parent)
            try:
                # Custom pretty printer: overall indent; keep simple objects (e.g. top5 entries) on one line
                out_path.write_text(_json_dumps_compact(data, indent=2))
            except Exception as e:
                print(f"[input_for_model] Failed to write {out_path}: {e}")
    else:
        # Parallel processing
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_task = {}
            for audio_path, split in tasks:
                fut = executor.submit(
                    _build_one_json,
                    audio_path=audio_path,
                    split=split,
                    run_root=run_root,
                    dataset_root=dataset_root,
                )
                future_to_task[fut] = (audio_path, split)
            
            for future in as_completed(future_to_task):
                audio_path, split = future_to_task[future]
                try:
                    result = future.result()
                    if result is None:
                        continue
                    
                    stem = result["stem"]
                    split = result["split"]
                    data = result["data"]
                    
                    # Keep relative subdirectory structure (nested stems -> nested JSON paths)
                    out_split_dir = run_root / "input_for_model" / split
                    out_path = out_split_dir.joinpath(*stem.split("/")).with_suffix(".json")
                    _ensure_dir(out_path.parent)
                    try:
                        out_path.write_text(_json_dumps_compact(data, indent=2))
                    except Exception as e:
                        print(f"[input_for_model] Failed to write {out_path}: {e}")
                except Exception as e:
                    print(f"[input_for_model] Failed to process {audio_path}: {e}")


def _tool_coverage(tool_name: str, run_root: Path) -> Optional[Dict[str, Any]]:
    """Check each audio's required artifact, rather than one matching glob."""
    suffixes = {
        'whisper_transcribe_lab': '.lab', 'mfa_align_from_lab': '.TextGrid',
        'wavelet': '.prom', 'yamnet_frame_level': '_frame_results.csv',
        'respiro_breath_detection': '_breath_intervals.txt',
        'sense_of_environment': '_analysis.md', 'sidon_clean_wav': '.wav',
        'speaker_stability_ecapa': '_similarity.txt',
    }
    if tool_name not in suffixes:
        return None
    source = audio_paths(run_root)['audio_16k_root']
    expected = sorted(source.rglob('*.wav'))
    output = audio_paths(run_root)["clean_audio_root"] if tool_name == "sidon_clean_wav" else run_root/tool_name
    missing = []
    for wav in expected:
        rel = wav.relative_to(source)
        name = wav.stem + suffixes[tool_name]
        p = output/rel.parent/name
        if not p.is_file():
            candidates = list(output.rglob(name))
            p = candidates[0] if len(candidates)==1 else p
        if not p.is_file():
            missing.append(rel.as_posix())
        elif tool_name in {'whisper_transcribe_lab','wavelet','mfa_align_from_lab'} and not p.read_text(encoding='utf-8',errors='replace').strip():
            missing.append(rel.as_posix())
    return {'expected':len(expected),'present':len(expected)-len(missing),'missing':missing,'complete':bool(expected) and not missing}


def _process_one_target(
    *,
    tool: Dict[str, Any],
    tool_name: str,
    split_name: str,
    target: Path,
    idx: int,
    total_targets: int,
    run_root: Path,
    dataset_root: Path,
    split_meta: Dict[str, Dict[str, str]],
    run_id: str,
    uses_run_dir: bool,
    workdir: Path,
    runner: RunnerSpec,
    timeout_s: int,
    stdout_tail_chars: int,
    stderr_tail_chars: int,
    env_vars: Dict[str, str],
    requires_env: List[str],
    artifacts: List[str],
    dry_run: bool,
    skip_existing: bool,
    quiet: bool = False,
    stream_subprocess: bool = True,
) -> Dict[str, Any]:
    """Process a single target (file or directory)."""
    target_name = target.name if target.is_file() else target
    if not quiet:
        print(f"[{tool_name}] Processing ({idx+1}/{total_targets}): {split_name}/{target_name}")
    
    # Determine run_dir
    mode = tool.get("mode", "per_file")
    batch_splits = tool.get("batch_splits", False)
    if mode == "single":
        run_dir = run_root / tool_name
    elif batch_splits and split_name == "all_splits":
        # Batch mode: use tool_name as run_dir, output will maintain directory structure.
        # For sidon_clean_wav_resample_to_16k, avoid creating an extra top-level folder
        # named after the tool; just use run_root as run_dir.
        if tool_name == "sidon_clean_wav_resample_to_16k":
            run_dir = run_root
        else:
            run_dir = run_root / tool_name
    elif target.is_file():
        if uses_run_dir:
            safe_name = target.stem.replace("/", "_").replace("\\", "_")
            if len(safe_name) > 100:
                safe_name = safe_name[:100] + f"_{idx:05d}"
            dir_name = safe_name
            run_dir = run_root / tool_name / split_name / dir_name
        else:
            run_dir = run_root / tool_name / split_name
    else:
        run_dir = run_root / tool_name / split_name
    
    _ensure_dir(run_dir)
    
    # Placeholder mapping
    meta_row = split_meta.get(split_name, {}).get(target.name, {})
    input_basename = target.stem if target.is_file() else target.name
    input_name = target.name if target.is_file() else target.name
    
    # Get all splits for batch mode - extract from dataset_root subdirectories
    # This assumes splits are subdirectories of dataset_root
    all_splits = []
    if dataset_root.exists() and dataset_root.is_dir():
        for item in dataset_root.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                all_splits.append(item.name)
    all_splits_str = ",".join(sorted(all_splits)) if all_splits else ""
    
    mapping: Dict[str, str] = {
        "dataset_root": str(dataset_root),
        "split": split_name,
        "splits": all_splits_str,  # Comma-separated list of all splits for batch mode
        "input": str(target),
        "input_dir": str(target),
        "input_basename": input_basename,
        "input_name": input_name,
        "run_id": run_id,
        "run_root": str(run_root),
        "run_dir": str(run_dir),
        "tool": tool_name,
    }
    mapping.update({k:str(v) for k,v in audio_paths(run_root).items()})
    for k, v in meta_row.items():
        mapping[f"meta__{k}"] = str(v)
    
    # Check if should skip (incremental_artifacts: still run tool; pass per-file skip flags)
    incremental = bool(tool.get("incremental_artifacts", False))
    if skip_existing and not dry_run and not incremental:
        coverage = _tool_coverage(tool_name, run_root)
        if _check_artifacts_exist(artifacts, mapping) and (coverage is None or coverage['complete']):
            if not quiet:
                print(f"  ⊘ Skipped (artifacts already exist)")
            return {
                "split": split_name,
                "target": str(target),
                "target_index": idx,
                "target_kind": "dir" if target.is_dir() else "file",
                "run_dir": str(run_dir),
                "command_rendered": "",
                "runner": {"type": runner.type, "env": runner.env},
                "timeout_s": timeout_s,
                "dry_run": dry_run,
                "returncode": None,
                "elapsed_s": 0.0,
                "stdout_tail": "",
                "stderr_tail": "",
                "artifacts": _resolve_artifacts([str(x) for x in _format_placeholders(artifacts, mapping)]),
                "skipped": True,
            }
    
    # Format command
    cmd_spec = tool["command"]
    cmd_formatted = _format_placeholders(cmd_spec, mapping)
    extra_skip = tool.get("skip_existing_extra_args") or []
    if skip_existing and extra_skip:
        if isinstance(cmd_formatted, list):
            cmd_str = _shlex_join([str(x) for x in cmd_formatted] + [str(x) for x in extra_skip])
        else:
            cmd_str = str(cmd_formatted) + " " + _shlex_join([str(x) for x in extra_skip])
    elif isinstance(cmd_formatted, list):
        cmd_str = _shlex_join([str(x) for x in cmd_formatted])
    else:
        cmd_str = str(cmd_formatted)
    
    # Format environment
    env_formatted = _format_placeholders(env_vars, mapping)
    env_final: Dict[str, str] = {}
    for k, v in env_formatted.items():
        if v.startswith("${") and v.endswith("}"):
            env_final[k] = os.getenv(v[2:-1], "")
        else:
            env_final[k] = v
    for k in requires_env:
        if k not in env_final:
            env_final[k] = os.getenv(k, "")
    
    shell_script = _build_shell_script(
        workdir=workdir,
        runner=runner,
        env_vars=env_final,
        cmd=cmd_str,
    )
    
    run_entry: Dict[str, Any] = {
        "split": split_name,
        "target": str(target),
        "target_index": idx,
        "target_kind": "dir" if target.is_dir() else "file",
        "run_dir": str(run_dir),
        "command_rendered": cmd_str,
        "runner": {"type": runner.type, "env": runner.env},
        "timeout_s": timeout_s,
        "dry_run": dry_run,
    }
    
    if dry_run:
        run_entry["returncode"] = None
        run_entry["elapsed_s"] = 0.0
        run_entry["stdout_tail"] = ""
        run_entry["stderr_tail"] = ""
        run_entry["artifacts"] = []
        if not quiet:
            print(f"  [DRY-RUN] Would run:")
            print(f"    {cmd_str}")
    else:
        if not quiet:
            print(f"  Running command (timeout: {timeout_s}s):")
            print(f"    {cmd_str}")
        rc, elapsed, out_full, err_full, out_tail, err_tail = _run_one(
            shell_script=shell_script,
            timeout_s=timeout_s,
            stdout_tail_chars=stdout_tail_chars,
            stderr_tail_chars=stderr_tail_chars,
            output_dir=run_dir,
            quiet=quiet,
            stream_to_terminal=stream_subprocess,
        )

        run_entry["returncode"] = rc
        run_entry["elapsed_s"] = elapsed
        run_entry["stdout_tail"] = out_tail
        run_entry["stderr_tail"] = err_tail
        
        artifact_patterns = _format_placeholders(artifacts, mapping)
        run_entry["artifacts"] = _resolve_artifacts([str(x) for x in artifact_patterns])

        # Guardrail: whisper may return rc=0 but still generate no .lab outputs.
        # Treat this as a failed run so downstream/UI can surface it clearly.
        if tool_name == "whisper_transcribe_lab" and rc == 0 and len(run_entry["artifacts"]) == 0:
            rc = 2
            run_entry["returncode"] = rc
            extra = "whisper finished with rc=0 but produced no .lab artifacts"
            run_entry["stderr_tail"] = ((run_entry.get("stderr_tail") or "") + ("\n" if run_entry.get("stderr_tail") else "") + extra)[-stderr_tail_chars:]
        coverage = _tool_coverage(tool_name, run_root)
        if coverage is not None:
            run_entry['coverage'] = coverage
            if rc == 0 and not coverage['complete']:
                rc = 2
                run_entry['returncode'] = rc
                run_entry['stderr_tail'] = (run_entry.get('stderr_tail','') + '\nIncomplete per-audio artifacts: ' + json.dumps(coverage,ensure_ascii=False))[-stderr_tail_chars:]
        
        if not quiet:
            if rc == 0:
                print(f"  ✓ Success (elapsed: {_format_runtime(elapsed)})")
                if run_entry["artifacts"]:
                    print(f"    Generated {len(run_entry['artifacts'])} artifact(s)")
            else:
                print(f"  ✗ Failed (returncode={rc}, elapsed: {_format_runtime(elapsed)})")
                if run_entry["stderr_tail"]:
                    stderr_lines = [line for line in run_entry["stderr_tail"].split("\n") if line.strip()]
                    if stderr_lines:
                        print(f"    Error output (last {min(10, len(stderr_lines))} lines):")
                        for line in stderr_lines[-10:]:
                            print(f"      {line}")
    
    return run_entry


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset-root",
        type=str,
        default=str(_DEFAULT_DATASET_ROOT),
        help="Directory containing input audio files (recursively scanned)",
    )
    ap.add_argument(
        "--tools-config",
        type=str,
        default=str(_DEFAULT_TOOLS_CONFIG),
        help="JSON file defining tools and how to run them",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(_DEFAULT_OUT_DIR),
        help="Directory to store per-run outputs and the final report JSON",
    )
    ap.add_argument("--recursive", action="store_true", default=True, help="Recursively find audio files (default: enabled)")
    ap.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Max files from dataset scan for per_file tools and reporting (0 = no limit). "
        "Does not limit batch/per_split_dir tools or input_for_model (uses resample_to_16k).",
    )
    ap.add_argument("--only-tools", type=str, default="", help="Comma-separated tool names to run (optional)")
    ap.add_argument(
        "--skip-env-check",
        action="store_true",
        help="Skip preflight environment check (see scripts/check_envs.py)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Only render commands; do not execute")
    ap.add_argument("--timeout-s", type=int, default=1800, help="Per-command timeout seconds")
    ap.add_argument("--stdout-tail", type=int, default=4000, help="Chars of stdout to keep per run")
    ap.add_argument("--stderr-tail", type=int, default=4000, help="Chars of stderr to keep per run")
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel workers (1 = sequential)")
    ap.add_argument(
        "--tool-parallelism",
        type=int,
        default=2,
        help="Number of tools to run in parallel when dependencies allow (lower reduces CPU/GPU/disk contention)",
    )
    ap.add_argument("--skip-existing", action="store_true", help="Skip files if all artifacts already exist")
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce pipeline messages and disable live subprocess log streaming",
    )
    ap.add_argument(
        "--report-path",
        type=str,
        default="",
        help="Optional path to write report.json to (useful when running multiple stages in parallel).",
    )
    ap.add_argument(
        "--no-stream-subprocess",
        action="store_true",
        help="Do not print tool stdout/stderr live (still saves tails to report). Use with many workers if logs interleave too much.",
    )
    ap.add_argument(
        "--no-build-input-for-model",
        action="store_true",
        help="Skip building input_for_model JSON summaries after all tools finish (by default they are built).",
    )
    ap.add_argument(
        "--build-input-for-model",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--rebuild-input-for-model",
        type=str,
        default="",
        help="If set to an existing run_root path, only rebuild input_for_model JSONs from existing artifacts.",
    )
    ap.add_argument('--audio-16k-dir', help='Existing mono 16 kHz WAVs with matching relative IDs; read directly')
    ap.add_argument('--audio-cache-dir', help='Location for necessary audio transformations, separate from feature outputs')
    ap.add_argument('--clean-audio-dir', help='Existing restored WAVs with matching relative IDs; skip Sidon')
    ap.add_argument('--clean-audio-16k-dir', help='Existing restored mono 16 kHz WAVs; skip Sidon and its resampling')
    args = ap.parse_args(argv)

    if not args.skip_env_check and not args.dry_run and not args.rebuild_input_for_model:
        check_script = _MODULE_ROOT.parent / "scripts" / "check_envs.py"
        if check_script.exists():
            print("[pipeline] Running environment check (scripts/check_envs.py --stage 1)...")
            rc = subprocess.run(
                [sys.executable, str(check_script), "--stage", "1"],
                cwd=str(_MODULE_ROOT.parent),
            ).returncode
            if rc != 0:
                print("[pipeline] Environment check failed. Run bash scripts/setup_envs.sh first, or use --skip-env-check to skip.")
                return rc

    # Special mode: only rebuild input_for_model JSONs for an existing run_root.
    if args.rebuild_input_for_model:
        run_root = Path(args.rebuild_input_for_model).resolve()
        if not run_root.exists():
            print(f"[input_for_model] run_root does not exist: {run_root}")
            return 1

        splits = [""]
        input_files, source = _input_for_model_source_files(run_root, {"": []})
        total_wavs = len(input_files.get("", []))
        if total_wavs == 0:
            print(
                "[input_for_model] No .wav files found under resample_to_16k/. "
                "Please check run_root layout."
            )
            return 1

        print(
            f"[input_for_model] Rebuilding JSONs under: {run_root / 'input_for_model'} "
            f"({total_wavs} source wav(s) from {source})"
        )
        _build_input_for_model_jsons(
            run_root=run_root,
            dataset_root=Path(args.dataset_root).resolve(),
            splits=splits,
            split_files=input_files,
            workers=args.workers,
        )
        print("[input_for_model] Done.")
        return 0

    dataset_root = Path(args.dataset_root).resolve()
    tools_config = Path(args.tools_config).resolve()
    out_dir = Path(args.out_dir).resolve()
    _ensure_dir(out_dir)

    # Write tool outputs directly under --out-dir (no extra timestamp subfolder).
    run_id = out_dir.name
    run_root = out_dir
    _ensure_dir(run_root)
    
    # Record start time for total runtime calculation
    pipeline_start_time = time.time()

    cfg = json.loads(tools_config.read_text())
    tools: List[Dict[str, Any]] = cfg.get("tools", [])
    defaults: Dict[str, Any] = cfg.get("defaults", {})
    only_tools = {x.strip() for x in args.only_tools.split(",") if x.strip()}
    if only_tools:
        tools = [t for t in tools if t.get("name") in only_tools]

    splits = [""]
    if not args.quiet:
        print(f"[pipeline] Scanning audio files under: {dataset_root} (recursive={bool(args.recursive)})")

    report: Dict[str, Any] = {
        "run_id": run_id,
        "started_at": _utc_now_iso(),
        "dataset_root": str(dataset_root),
        "tools_config": str(tools_config),
        "host": {
            "cwd": os.getcwd(),
            "python": sys.executable,
        },
        "settings": {
            "splits": splits,
            "recursive": bool(args.recursive),
            "max_files": int(args.max_files),
            "dry_run": bool(args.dry_run),
            "timeout_s": int(args.timeout_s),
            "workers": int(args.workers),
            "tool_parallelism": int(args.tool_parallelism),
            "skip_existing": bool(args.skip_existing),
            "stream_subprocess": bool(not args.no_stream_subprocess and not args.quiet),
            "build_input_for_model": bool(not args.no_build_input_for_model),
        },
        "splits_summary": {},
        "tools": [],
    }

    # Enumerate audio files under dataset_root
    split_files: Dict[str, List[Path]] = {}
    split_meta: Dict[str, Dict[str, Dict[str, str]]] = {}
    all_files = _list_audio_files(dataset_root, bool(args.recursive))
    routing = configure_audio_paths(run_root, dataset_root, all_files,
        args.audio_16k_dir, args.audio_cache_dir, args.clean_audio_dir, args.clean_audio_16k_dir)
    report['audio_routing'] = routing
    files = all_files
    if args.max_files and len(files) > args.max_files:
        files = files[: args.max_files]
    split_files[""] = files
    split_meta[""] = _load_meta_csv(dataset_root / "audio_meta.csv")
    report["splits_summary"][""] = {
        "dir": str(dataset_root),
        "num_audio_files": len(all_files),
        "num_audio_files_for_per_file_tools": len(files),
        "meta_csv": str(dataset_root / "audio_meta.csv"),
        "has_meta": (dataset_root / "audio_meta.csv").exists(),
    }

    def _default_tool_dependencies(tool_names: Sequence[str]) -> Dict[str, List[str]]:
        deps: Dict[str, List[str]] = {name: [] for name in tool_names}
        # Core preprocess chain
        if "resample_to_16k" in deps:
            deps["resample_to_16k"].append("convert_mp3_to_wav")
        # Main ASR/align/prosody chain
        if "whisper_transcribe_lab" in deps:
            deps["whisper_transcribe_lab"].append("resample_to_16k")
        if "mfa_align_from_lab" in deps:
            deps["mfa_align_from_lab"].append("whisper_transcribe_lab")
        if "wavelet" in deps:
            deps["wavelet"].append("mfa_align_from_lab")
        # Side branches from resample
        if "sense_of_environment" in deps:
            deps["sense_of_environment"].append("resample_to_16k")
        if "respiro_breath_detection" in deps:
            deps["respiro_breath_detection"].append("resample_to_16k")
        if "sidon_clean_wav" in deps:
            deps["sidon_clean_wav"].append("resample_to_16k")
        # Sidon downstream chain
        if "sidon_clean_wav_resample_to_16k" in deps:
            deps["sidon_clean_wav_resample_to_16k"].append("sidon_clean_wav")
        if "speaker_stability_ecapa" in deps:
            deps["speaker_stability_ecapa"].append("sidon_clean_wav_resample_to_16k")
        if "yamnet_frame_level" in deps:
            deps["yamnet_frame_level"].append("resample_to_16k")
        return deps

    def _run_tool(tool: Dict[str, Any]) -> Dict[str, Any]:
        if tool.get('name') in routing['reused_stages']:
            return {'name':tool['name'], 'status':'ok', 'runs':[], 'reused_audio':True,
                    'note':'Shared input path; no audio copy or conversion executed'}
        tool_name = tool.get("name") or "unnamed"
        workdir = _resolve_workdir(str(tool["workdir"]), tools_config)

        runner_cfg = tool.get("runner", defaults.get("runner", {"type": "conda"}))
        runner = RunnerSpec(type=runner_cfg.get("type", "conda"), env=runner_cfg.get("env"))

        timeout_s = int(tool.get("timeout_s", defaults.get("timeout_s", args.timeout_s)))
        mode = tool.get("mode", "per_file")  # per_file | per_split_dir | single
        batch_splits = tool.get("batch_splits", False)  # If True, process all splits in one command
        requires_env: List[str] = tool.get("requires_env", [])
        env_vars: Dict[str, str] = dict(tool.get("env", {}))
        artifacts: List[str] = tool.get("artifacts", [])

        tool_entry: Dict[str, Any] = {
            "name": tool_name,
            "workdir": str(workdir),
            "runner": {"type": runner.type, "env": runner.env},
            "mode": mode,
            "runs": [],
            "status": "ok",
        }

        # Validate required env vars are present (either provided in tool.env or process env).
        missing = []
        for k in requires_env:
            if k in env_vars:
                continue
            if not os.getenv(k):
                missing.append(k)
        if missing:
            tool_entry["status"] = "skipped_missing_env"
            tool_entry["missing_env"] = missing
            return tool_entry

        if mode not in {"per_file", "per_split_dir", "single"}:
            tool_entry["status"] = "skipped_invalid_mode"
            tool_entry["error"] = f"Unsupported mode: {mode}"
            return tool_entry

        if mode == "single":
            # Single mode: run once, not per split
            targets: List[Tuple[str, Path]] = [("all", run_root)]
        elif mode == "per_split_dir" and batch_splits:
            # Batch mode: process all splits in one command
            # Use dataset_root as input, tool should handle all subdirectories
            targets: List[Tuple[str, Path]] = [("all_splits", dataset_root)]
        else:
            # per_file or per_split_dir: iterate over splits
            targets = []
            for split in splits:
                if mode == "per_split_dir":
                    targets.append((split, dataset_root / split))
                else:
                    targets.extend([(split, p) for p in split_files.get(split, [])])

        # Check if command or artifacts use {run_dir} placeholder
        cmd_str_repr = str(tool.get("command", ""))
        artifacts_str_repr = str(tool.get("artifacts", []))
        uses_run_dir = "{run_dir}" in cmd_str_repr or "{run_dir}" in artifacts_str_repr

        total_targets = len(targets)
        
        # Prepare arguments for parallel processing
        process_args = [
            {
                "tool": tool,
                "tool_name": tool_name,
                "split_name": split_name,
                "target": target,
                "idx": idx,
                "total_targets": total_targets,
                "run_root": run_root,
                "dataset_root": dataset_root,
                "split_meta": split_meta,
                "run_id": run_id,
                "uses_run_dir": uses_run_dir,
                "workdir": workdir,
                "runner": runner,
                "timeout_s": timeout_s,
                "stdout_tail_chars": int(args.stdout_tail),
                "stderr_tail_chars": int(args.stderr_tail),
                "env_vars": env_vars,
                "requires_env": requires_env,
                "artifacts": artifacts,
                "dry_run": bool(args.dry_run),
                "skip_existing": bool(args.skip_existing),
                "quiet": bool(args.quiet),
                "stream_subprocess": bool(not args.no_stream_subprocess and not args.quiet),
            }
            for idx, (split_name, target) in enumerate(targets)
        ]
        
        # Process targets sequentially or in parallel
        if args.workers == 1:
            # Sequential processing
            for proc_args in process_args:
                run_entry = _process_one_target(**proc_args)
                if run_entry.get("returncode") not in (0, None) and tool_entry["status"] == "ok":
                    tool_entry["status"] = "has_failures"
                tool_entry["runs"].append(run_entry)
        else:
            # Parallel processing with ThreadPoolExecutor
            # Using threads instead of processes to share tool config and avoid pickling issues
            completed = 0
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                future_to_args = {
                    executor.submit(_process_one_target, **proc_args): proc_args
                    for proc_args in process_args
                }
                
                pending_runs: Dict[int, Dict[str, Any]] = {}
                for future in as_completed(future_to_args):
                    proc_args = future_to_args[future]
                    completed += 1
                    if not args.quiet and completed % max(1, total_targets // 10) == 0:
                        print(f"  [{tool_name}] Progress: {completed}/{total_targets} completed")
                    ix = proc_args["idx"]
                    try:
                        run_entry = future.result()
                        if run_entry.get("returncode") not in (0, None) and tool_entry["status"] == "ok":
                            tool_entry["status"] = "has_failures"
                        pending_runs[ix] = run_entry
                    except Exception as e:
                        if not args.quiet:
                            print(f"  ✗ Exception processing {proc_args['target']}: {e}")
                        if tool_entry["status"] == "ok":
                            tool_entry["status"] = "has_failures"
                        pending_runs[ix] = {
                            "split": proc_args["split_name"],
                            "target": str(proc_args["target"]),
                            "target_index": ix,
                            "target_kind": "dir" if proc_args["target"].is_dir() else "file",
                            "run_dir": "",
                            "command_rendered": "",
                            "runner": {"type": runner.type, "env": runner.env},
                            "timeout_s": timeout_s,
                            "dry_run": bool(args.dry_run),
                            "returncode": 1,
                            "elapsed_s": 0.0,
                            "stdout_tail": "",
                            "stderr_tail": f"Exception: {e}",
                            "artifacts": [],
                            "error": str(e),
                        }
                for ix in range(total_targets):
                    if ix in pending_runs:
                        tool_entry["runs"].append(pending_runs[ix])

        return tool_entry

    # Dependency-aware scheduling across tools
    tool_order = [t.get("name") or "unnamed" for t in tools]
    tools_by_name: Dict[str, Dict[str, Any]] = {t.get("name") or "unnamed": t for t in tools}
    deps = _default_tool_dependencies(tool_order)
    done: set = set()
    pending: set = set(tool_order)
    tool_entries_by_name: Dict[str, Dict[str, Any]] = {}

    def _dependency_failed(name: str) -> bool:
        entry = tool_entries_by_name.get(name, {})
        return entry.get("status") != "ok"

    while pending:
        ready = [
            name
            for name in tool_order
            if name in pending and all((d not in tools_by_name) or (d in done) for d in deps.get(name, []))
        ]

        if not ready:
            # Fallback for unexpected dependency cycles: preserve configured order.
            ready = [name for name in tool_order if name in pending][:1]

        wave_size = max(1, min(len(ready), int(args.tool_parallelism)))
        current_wave = ready[:wave_size]

        runnable_wave: List[str] = []
        for name in current_wave:
            failed_dependencies = [
                dep
                for dep in deps.get(name, [])
                if dep in tools_by_name and _dependency_failed(dep)
            ]
            if failed_dependencies:
                tool_entries_by_name[name] = {
                    "name": name,
                    "workdir": str(
                        _resolve_workdir(
                            str(tools_by_name[name]["workdir"]), tools_config
                        )
                    ),
                    "runner": tools_by_name[name].get(
                        "runner", defaults.get("runner", {"type": "conda"})
                    ),
                    "mode": tools_by_name[name].get("mode", "per_file"),
                    "runs": [],
                    "status": "skipped_dependency_failure",
                    "failed_dependencies": failed_dependencies,
                }
                if not args.quiet:
                    print(
                        f"[pipeline] Skipping {name}: failed dependency "
                        f"{', '.join(failed_dependencies)}",
                        flush=True,
                    )
            else:
                runnable_wave.append(name)

        if not args.quiet:
            print(f"\n[pipeline] Stage: {', '.join(current_wave)}", flush=True)

        if len(runnable_wave) == 1:
            name = runnable_wave[0]
            tool_entries_by_name[name] = _run_tool(tools_by_name[name])
        elif runnable_wave:
            with ThreadPoolExecutor(max_workers=len(runnable_wave)) as executor:
                future_to_name = {
                    executor.submit(_run_tool, tools_by_name[name]): name
                    for name in runnable_wave
                }
                for future in as_completed(future_to_name):
                    name = future_to_name[future]
                    tool_entries_by_name[name] = future.result()

        for name in current_wave:
            done.add(name)
            pending.remove(name)

    # Keep report output stable in configured order.
    report["tools"] = [tool_entries_by_name[name] for name in tool_order if name in tool_entries_by_name]

    failed_statuses = {
        "has_failures",
        "skipped_missing_env",
        "skipped_invalid_mode",
        "skipped_dependency_failure",
    }
    failed_tools = [
        entry.get("name", "unnamed")
        for entry in report["tools"]
        if entry.get("status") in failed_statuses
    ]

    # Aggregate tool outputs into per-file JSON only after every requested tool
    # succeeds. This prevents stale artifacts from an earlier run from being
    # presented as the output of a failed rerun.
    input_build_failed = bool(failed_tools)
    if failed_tools and not args.no_build_input_for_model:
        print(
            "[input_for_model] Skipping JSON build because these tools failed "
            f"or were blocked: {', '.join(failed_tools)}"
        )
    elif not args.no_build_input_for_model:
        try:
            input_files, source = _input_for_model_source_files(run_root, split_files)
            total_wavs = len(input_files.get("", []))
            if not args.quiet:
                print(
                    f"\n[input_for_model] Building JSON summaries "
                    f"({total_wavs} source wav(s) from {source})..."
                )
            if total_wavs == 0:
                print("[input_for_model] No source wav files found; skipping JSON build.")
            else:
                _build_input_for_model_jsons(
                    run_root=run_root,
                    dataset_root=dataset_root,
                    splits=splits,
                    split_files=input_files,
                    workers=args.workers,
                )
        except Exception as e:
            print(f"[input_for_model] Failed to build JSON summaries: {e}")
            input_build_failed = True

    report["finished_at"] = _utc_now_iso()
    
    # Calculate total runtime
    pipeline_end_time = time.time()
    total_runtime = pipeline_end_time - pipeline_start_time
    report["total_runtime_seconds"] = total_runtime
    report["total_runtime_formatted"] = _format_runtime(total_runtime)

    report_path = Path(args.report_path) if args.report_path else (run_root / "report.json")
    _ensure_dir(report_path.parent)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    
    # Print summary with runtime
    print(f"\n{'='*60}")
    print(f"[pipeline] Summary")
    print(f"{'='*60}")
    print(f"Run ID: {run_id}")
    print(f"Started: {report['started_at']}")
    print(f"Finished: {report['finished_at']}")
    print(f"Total runtime: {report['total_runtime_formatted']} ({total_runtime:.2f} seconds)")
    
    # Print per-tool summary
    print(f"\nTools processed: {len(report['tools'])}")
    for tool_entry in report["tools"]:
        tool_name = tool_entry.get("name", "unnamed")
        status = tool_entry.get("status", "unknown")
        num_runs = len(tool_entry.get("runs", []))
        successful = sum(1 for r in tool_entry.get("runs", []) if r.get("returncode") == 0)
        skipped = sum(1 for r in tool_entry.get("runs", []) if r.get("skipped"))
        failed = sum(
            1 for r in tool_entry.get("runs", [])
            if r.get("returncode") not in (0, None)
        )
        tool_total_time = sum(r.get("elapsed_s", 0.0) for r in tool_entry.get("runs", []))
        
        status_symbol = "✓" if status == "ok" else "✗" if status == "has_failures" else "⊘"
        print(f"  {status_symbol} {tool_name}: {successful} successful, "
              f"{skipped} cached, {failed} failed, runtime: {_format_runtime(tool_total_time)}")
    
    print(f"{'='*60}")
    print(f"[pipeline] wrote report: {report_path}")
    pipeline_failed = input_build_failed or any(
        entry.get("status") in failed_statuses for entry in report["tools"]
    )
    return 1 if pipeline_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
