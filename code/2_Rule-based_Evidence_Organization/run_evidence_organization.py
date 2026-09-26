from __future__ import annotations

import argparse
import os
import json
from statistics import mean
from typing import Dict, Any, List, Tuple


def safe_mean(values: List[float], default: float = 0.0) -> float:
    return mean(values) if values else default


def round3(x: float) -> float:
    """Keep 3 decimal places."""
    return float(f"{float(x):.3f}")


def fmt_num(x: Any) -> Any:
    if isinstance(x, (int, float)):
        return round3(float(x))
    return x


def bucket_strength(avg_stress: float) -> str:
    if avg_stress <= 0.3:
        return "very_weak"
    if avg_stress <= 0.6:
        return "weak"
    if avg_stress <= 0.9:
        return "medium"
    if avg_stress <= 1.2:
        return "strong"
    return "very_strong"


def bucket_boundary(score: float) -> str:
    if score <= 0.1:
        return "very_weak"
    if score <= 0.4:
        return "weak"
    if score <= 0.8:
        return "medium"
    if score <= 1.2:
        return "strong"
    return "very_strong"


def bucket_length(duration: float) -> str:
    if duration <= 0.0:
        return "none"
    if duration < 2.0:
        return "short"
    if duration < 5.0:
        return "medium"
    if duration < 10.0:
        return "long"
    if duration < 20.0:
        return "very_long"
    return "ultra_long"


def bucket_gap(gap: float) -> str:
    if gap <= 0.0:
        return "none"
    if gap < 0.1:
        return "short"
    if gap < 0.3:
        return "medium"
    if gap < 0.7:
        return "long"
    if gap < 1.5:
        return "very_long"
    return "ultra_long"


def bucket_token_duration(sec: float) -> str:
    """
    Token durations are usually much shorter than utterance durations.
    Reuse the same thresholds as gap bucketing for a compact, stable tag space.
    """
    return bucket_gap(sec)


def bucket_speed(words_per_second: float) -> str:
    if words_per_second < 1.0:
        return "very_slow"
    if words_per_second < 2.0:
        return "slow"
    if words_per_second < 3.5:
        return "medium"
    if words_per_second < 5.0:
        return "fast"
    return "very_fast"


def bucket_prominence(prominent_ratio: float) -> str:
    if prominent_ratio < 0.05:
        return "none"
    if prominent_ratio < 0.2:
        return "local"
    if prominent_ratio < 0.5:
        return "scattered"
    return "dominant"


def bucket_speech_dominance(pause_ratio: float) -> str:
    if pause_ratio < 0.1:
        return "stable_speech_dominant"
    if pause_ratio < 0.25:
        return "speech_dominant"
    if pause_ratio < 0.4:
        return "speech_weakened"
    return "transitional_weakened"


def bucket_count(n: int) -> str:
    if n <= 0:
        return "none"
    if n <= 3:
        return "few"
    if n <= 10:
        return "some"
    if n <= 30:
        return "many"
    return "very_many"


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def bucket_jitter(local_percent: Any) -> str:
    """Praat local jitter rules used by the Stage-1 acoustic analyzer."""
    value = _number(local_percent)
    if value is None:
        return "not_assessable"
    if value < 0.1:
        return "very_low_possible_synthetic"
    if value < 0.5:
        return "low"
    if value < 1.0:
        return "normal"
    if value < 2.0:
        return "slightly_high"
    return "abnormally_high"


def bucket_shimmer(local_percent: Any) -> str:
    """Praat local shimmer rules used by the Stage-1 acoustic analyzer."""
    value = _number(local_percent)
    if value is None:
        return "not_assessable"
    if value < 0.5:
        return "very_low_possible_synthetic"
    if value < 2.0:
        return "low"
    if value < 5.0:
        return "normal"
    if value < 10.0:
        return "slightly_high"
    return "abnormally_high"


def bucket_hnr(hnr_db: Any) -> str:
    value = _number(hnr_db)
    if value is None:
        return "not_assessable"
    if value < 5.0:
        return "low_noisy"
    if value < 10.0:
        return "moderate"
    if value < 20.0:
        return "normal"
    return "high_clear"


def bucket_rt60(rt60_seconds: Any) -> str:
    value = _number(rt60_seconds)
    if value is None:
        return "not_assessable"
    if value < 0.05:
        return "abnormally_short"
    if value < 0.10:
        return "very_short"
    if value < 2.0:
        return "normal"
    if value < 5.0:
        return "long"
    return "abnormally_long"


def bucket_mfcc_variation(coefficients: Any) -> str:
    if not isinstance(coefficients, list):
        return "not_assessable"
    values = [
        float(item["std"])
        for item in coefficients
        if isinstance(item, dict) and _number(item.get("std")) is not None
    ]
    if not values:
        return "not_assessable"
    avg_std = safe_mean(values)
    if avg_std < 1.0:
        return "abnormally_stable_possible_synthetic"
    if avg_std < 5.0:
        return "stable"
    if avg_std < 15.0:
        return "normal"
    return "highly_variable"


def bucket_pitch_variation(f0: Any) -> str:
    """Describe relative F0 variation without judging speaker sex or range."""
    if not isinstance(f0, dict):
        return "not_assessable"
    mean_hz = _number(f0.get("mean_hz"))
    std_hz = _number(f0.get("std_hz"))
    if mean_hz is None or std_hz is None or mean_hz <= 0:
        return "not_assessable"
    coefficient = std_hz / mean_hz
    if coefficient < 0.05:
        return "very_flat"
    if coefficient < 0.12:
        return "limited"
    if coefficient < 0.30:
        return "varied"
    return "highly_varied"


def acoustic_global_tags(data: Dict[str, Any]) -> Dict[str, str]:
    acoustic = data.get("acoustic_features", {}) or {}
    librosa = acoustic.get("librosa", {}) if isinstance(acoustic, dict) else {}
    praat = acoustic.get("praat", {}) if isinstance(acoustic, dict) else {}
    jitter = praat.get("jitter", {}) if isinstance(praat, dict) else {}
    shimmer = praat.get("shimmer", {}) if isinstance(praat, dict) else {}
    mfcc = librosa.get("mfcc", {}) if isinstance(librosa, dict) else {}

    tags = {
        "rt60_tag": bucket_rt60(
            librosa.get("rt60_seconds") if isinstance(librosa, dict) else None
        ),
        "jitter_tag": bucket_jitter(
            jitter.get("local_percent") if isinstance(jitter, dict) else None
        ),
        "shimmer_tag": bucket_shimmer(
            shimmer.get("local_percent") if isinstance(shimmer, dict) else None
        ),
        "hnr_tag": bucket_hnr(
            praat.get("hnr_db") if isinstance(praat, dict) else None
        ),
        "pitch_variation_tag": bucket_pitch_variation(
            praat.get("fundamental_frequency") if isinstance(praat, dict) else None
        ),
        "mfcc_variation_tag": bucket_mfcc_variation(
            mfcc.get("coefficients") if isinstance(mfcc, dict) else None
        ),
    }
    warning_tags = {
        "very_low_possible_synthetic",
        "abnormally_high",
        "low_noisy",
        "abnormally_stable_possible_synthetic",
        "abnormally_short",
        "abnormally_long",
    }
    warning_count = sum(value in warning_tags for value in tags.values())
    if warning_count >= 3:
        tags["acoustic_realism_tag"] = "suspicious"
    elif warning_count == 2:
        tags["acoustic_realism_tag"] = "needs_attention"
    elif warning_count == 1:
        tags["acoustic_realism_tag"] = "mostly_normal_with_warning"
    elif all(value == "not_assessable" for value in tags.values()):
        tags["acoustic_realism_tag"] = "not_assessable"
    else:
        tags["acoustic_realism_tag"] = "no_rule_based_warning"
    return tags


def bucket_ecapa_similarity(value: Any) -> str:
    """Bucket adjacent 6 s ECAPA windows; lower similarity means more drift."""
    score = _number(value)
    if score is None:
        return "not_assessable"
    if score < 0.70:
        return "possible_timbre_drift"
    if score < 0.80:
        return "unstable"
    if score < 0.85:
        return "borderline"
    return "stable"


def ecapa_transition_tags(data: Dict[str, Any]) -> List[str]:
    ecapa = data.get("speaker_stability_ecapa", {}) or {}
    scores = ecapa.get("adjacent_similarities", []) if isinstance(ecapa, dict) else []
    if not isinstance(scores, list):
        return []
    return [bucket_ecapa_similarity(score) for score in scores]


def ecapa_global_tag(transition_tags: List[str]) -> str:
    if not transition_tags:
        return "not_assessable"
    if "possible_timbre_drift" in transition_tags:
        return "possible_timbre_drift_detected"
    if "unstable" in transition_tags:
        return "speaker_unstable"
    if "borderline" in transition_tags:
        return "mostly_stable_with_borderline_transition"
    return "speaker_stable"


def analyse_single_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    duration = float(data.get("duration", 0.0) or 0.0)

    alignment = data.get("alignment", {}) or {}
    words: List[Dict[str, Any]] = alignment.get("words", []) or []

    stresses: List[float] = []
    boundaries: List[float] = []
    word_level: List[Dict[str, Any]] = []

    # Collect start/end times first for gap_after computation
    for idx, w in enumerate(words):
        if not isinstance(w, dict):
            continue
        start = fmt_num(w.get("start"))
        end = fmt_num(w.get("end"))
        dur = 0.0
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            dur = round3(max(0.0, float(end) - float(start)))

        prosody = (w or {}).get("prosody", {}) or {}
        stress = prosody.get("stress")
        boundary = prosody.get("boundary_score")

        stress_f = float(stress) if isinstance(stress, (int, float)) else 0.0
        boundary_f = float(boundary) if isinstance(boundary, (int, float)) else 0.0

        if isinstance(stress, (int, float)):
            stresses.append(stress_f)
        if isinstance(boundary, (int, float)):
            boundaries.append(boundary_f)

        # Placeholder; gap / tags / segment_break filled in the next pass
        word_level.append(
            {
                "token": w.get("text"),
                "start": start,
                "end": end,
                "duration_tag": bucket_token_duration(dur),
                "_stress": stress_f,
                "_boundary": boundary_f,
            }
        )

    avg_stress = safe_mean(stresses, 0.0)
    max_stress = max(stresses) if stresses else 0.0

    num_words = len(words)
    words_per_second = (num_words / duration) if (duration > 0 and num_words > 0) else 0.0

    # prominence: strong stress or boundary
    prominent_count = 0
    for s, b in zip(stresses, boundaries or [0.0] * len(stresses)):
        if s >= 1.0 or b >= 1.0:
            prominent_count += 1
    prominent_ratio = (prominent_count / num_words) if num_words > 0 else 0.0

    breath = data.get("breath_detection", {}) or {}
    intervals: List[Dict[str, Any]] = breath.get("intervals", []) or []
    total_pause = 0.0
    for it in intervals:
        # Some JSONs give duration directly, some only start/end
        if "duration" in it and isinstance(it["duration"], (int, float)):
            total_pause += float(it["duration"])
        else:
            s = it.get("start")
            e = it.get("end")
            if isinstance(s, (int, float)) and isinstance(e, (int, float)):
                total_pause += max(0.0, float(e) - float(s))
    pause_ratio = (total_pause / duration) if duration > 0 else 0.0

    # Global speaking rate and speech dominance (English)
    global_speed_label = bucket_speed(words_per_second)
    global_speech_dom_en = bucket_speech_dominance(pause_ratio)
    global_duration_tag = bucket_length(duration)
    global_strength_tag = bucket_strength(avg_stress)
    global_prominence_tag = bucket_prominence(prominent_ratio)
    acoustic_tags = acoustic_global_tags(data)
    speaker_transition_tags = ecapa_transition_tags(data)
    global_speaker_stability_tag = ecapa_global_tag(speaker_transition_tags)

    # Word-level gap / tags / repetition / segment breaks
    for i, w in enumerate(word_level):
        end = w.get("end")
        next_start = None
        if i + 1 < len(word_level):
            next_start = word_level[i + 1].get("start")

        if isinstance(end, (int, float)) and isinstance(next_start, (int, float)):
            gap_after = round3(max(0.0, float(next_start) - float(end)))
        else:
            gap_after = 0.0

        gap_after_tag = bucket_gap(gap_after)

        stress_tag = bucket_strength(float(w.get("_stress", 0.0)))
        boundary_tag = bucket_boundary(float(w.get("_boundary", 0.0)))

        # Repetition with next word (same token and very short gap)
        repeat_with_next = False
        if i + 1 < len(word_level):
            next_token = word_level[i + 1].get("token")
            if (
                isinstance(next_token, str)
                and isinstance(w.get("token"), str)
                and next_token.lower() == str(w.get("token")).lower()
                and gap_after < 0.1
            ):
                repeat_with_next = True

        # Whether to start a new segment here
        segment_break = False
        if gap_after_tag in {"long", "very_long", "ultra_long"} or boundary_tag in {
            "strong",
            "very_strong",
        }:
            segment_break = True

        # Expose tags and booleans only, not raw numeric values
        w["stress_tag"] = stress_tag
        w["boundary_tag"] = boundary_tag
        w["gap_after_tag"] = gap_after_tag
        w["repeat_with_next"] = repeat_with_next
        w["segment_break"] = segment_break
        w.pop("_stress", None)
        w.pop("_boundary", None)

    # Frame-level labels for segment secondary_label_mode
    frames: List[Dict[str, Any]] = []
    audio_cls = data.get("audio_classification", {}) or {}
    frames = audio_cls.get("frames", []) or []

    # Build segment_level
    segment_level: List[Dict[str, Any]] = []
    if word_level:
        seg_id = 1
        seg_start_idx = 0
        while seg_start_idx < len(word_level):
            # End index of current segment (inclusive)
            seg_end_idx = seg_start_idx
            while seg_end_idx < len(word_level) - 1:
                if word_level[seg_end_idx]["segment_break"]:
                    break
                seg_end_idx += 1

            seg_words = word_level[seg_start_idx : seg_end_idx + 1]
            seg_start = seg_words[0].get("start") or 0.0
            seg_end = seg_words[-1].get("end") or seg_start
            seg_duration = max(0.0, float(seg_end) - float(seg_start))
            seg_word_count = len(seg_words)
            tempo_tag = bucket_speed((seg_word_count / seg_duration) if seg_duration > 0 else 0.0)

            tokens = [str(w.get("token") or "") for w in seg_words]
            segment_text = " ".join(tokens).strip()

            # Strong stress / strong boundary words
            strong_stress_tokens = [
                str(w.get("token"))
                for w in seg_words
                if w.get("stress_tag") in {"strong", "very_strong"}
            ]
            strong_boundary_tokens = [
                str(w.get("token"))
                for w in seg_words
                if w.get("boundary_tag") in {"strong", "very_strong"}
            ]

            # Prominence distribution
            strong_count = len(
                {i for i, _ in enumerate(strong_stress_tokens)}
            ) + len({i for i, _ in enumerate(strong_boundary_tokens)})
            strong_ratio = (strong_count / seg_word_count) if seg_word_count > 0 else 0.0
            stress_profile = bucket_prominence(strong_ratio)

            end_boundary_tag = seg_words[-1].get("boundary_tag")
            pause_after_tag = seg_words[-1].get("gap_after_tag")

            repeat_flag = "yes" if any(w.get("repeat_with_next") for w in seg_words) else "no"

            # ECAPA uses 6 s windows with a 3 s hop. Similarity i compares
            # window i [3i, 3i+6] and i+1 [3i+3, 3i+9]; localize that
            # transition to the overlap interval [3i+3, 3i+6]. A linguistic
            # segment receives the most severe overlapping transition tag.
            ecapa_overlap_tags: List[str] = []
            for transition_index, transition_tag in enumerate(speaker_transition_tags):
                transition_start = 3.0 * (transition_index + 1)
                transition_end = transition_start + 3.0
                if float(seg_end) > transition_start and float(seg_start) < transition_end:
                    ecapa_overlap_tags.append(transition_tag)
            severity = {
                "not_assessable": 0,
                "stable": 1,
                "borderline": 2,
                "unstable": 3,
                "possible_timbre_drift": 4,
            }
            speaker_stability_tag = (
                max(ecapa_overlap_tags, key=lambda tag: severity[tag])
                if ecapa_overlap_tags
                else "not_assessable"
            )

            # Segment secondary_label_mode: most frequent non-Speech label in the interval
            class_scores: Dict[str, float] = {}
            for fr in frames:
                t = fr.get("time_sec")
                if not isinstance(t, (int, float)):
                    continue
                if not (seg_start <= float(t) <= seg_end):
                    continue
                top5 = fr.get("top5", []) or []
                for item in top5:
                    cls_name = item.get("class")
                    score = item.get("score")
                    if not isinstance(cls_name, str) or not isinstance(score, (int, float)):
                        continue
                    if cls_name == "Speech":
                        continue
                    class_scores[cls_name] = class_scores.get(cls_name, 0.0) + float(score)

            if class_scores:
                secondary_label_mode = max(class_scores.items(), key=lambda x: x[1])[0]
            else:
                secondary_label_mode = None

            segment_level.append(
                {
                    "segment_id": seg_id,
                    "start": seg_start,
                    "end": seg_end,
                    "segment_text": segment_text,
                    "word_count_tag": bucket_count(seg_word_count),
                    "duration_tag": bucket_length(seg_duration),
                    "tempo_tag": tempo_tag,
                    "stress_profile": stress_profile,
                    "end_boundary_tag": end_boundary_tag,
                    "pause_after_tag": pause_after_tag,
                    "repeat_flag": repeat_flag,
                    "strong_stress_tokens": strong_stress_tokens,
                    "strong_boundary_tokens": strong_boundary_tokens,
                    "frame_state_tag": global_speech_dom_en,
                    "secondary_label_mode": secondary_label_mode,
                    "speaker_stability_tag": speaker_stability_tag,
                }
            )

            seg_id += 1
            seg_start_idx = seg_end_idx + 1

    result = {
        "word_level": word_level,
        "segment_level": segment_level,
        "global_tags": {
            "duration_tag": global_duration_tag,
            "word_count_tag": bucket_count(num_words),
            "speed_tag": global_speed_label,
            "speech_dominance_tag": global_speech_dom_en,
            "strength_tag": global_strength_tag,
            "prominence_tag": global_prominence_tag,
            "end_boundary_mode_tag": bucket_boundary(max(boundaries) if boundaries else 0.0),
            **acoustic_tags,
            "speaker_stability_tag": global_speaker_stability_tag,
        },
    }
    return result


def dumps_word_level_compact(word_level: List[Dict[str, Any]], indent: str = "  ") -> str:
    lines: List[str] = ["["]
    for i, w in enumerate(word_level):
        token = json.dumps(w.get("token"), ensure_ascii=False)
        start = json.dumps(w.get("start"))
        end = json.dumps(w.get("end"))
        duration_tag = json.dumps(w.get("duration_tag"), ensure_ascii=False)
        stress_tag = json.dumps(w.get("stress_tag"), ensure_ascii=False)
        boundary_tag = json.dumps(w.get("boundary_tag"), ensure_ascii=False)
        gap_after_tag = json.dumps(w.get("gap_after_tag"), ensure_ascii=False)
        repeat_with_next = "true" if w.get("repeat_with_next") else "false"
        segment_break = "true" if w.get("segment_break") else "false"

        lines.append(f'{indent}{{')
        lines.append(
            f'{indent}  "token": {token},"start": {start},"end": {end},"duration_tag": {duration_tag},'
        )
        lines.append(
            f'{indent}  "stress_tag": {stress_tag},"boundary_tag": {boundary_tag},'
            f'"gap_after_tag": {gap_after_tag},"repeat_with_next": {repeat_with_next},'
            f'"segment_break": {segment_break}'
        )
        lines.append(f"{indent}}}{',' if i < len(word_level) - 1 else ''}")
    lines.append("]")
    return "\n".join(lines)


def dumps_segment_level_compact(segment_level: List[Dict[str, Any]], indent: str = "  ") -> str:
    """
    Compact segment objects into a few lines, similar to:
      {"segment_id": 5,"start": ...,"end": ...,"segment_text": "...","duration_tag": "...",
       "tempo_tag": "...",...,"strong_stress_tokens":[...],"strong_boundary_tokens":[...]}
    """
    lines: List[str] = ["["]
    for i, s in enumerate(segment_level):
        segment_id = json.dumps(s.get("segment_id"))
        start = json.dumps(s.get("start"))
        end = json.dumps(s.get("end"))
        segment_text = json.dumps(s.get("segment_text"), ensure_ascii=False)
        duration_tag = json.dumps(s.get("duration_tag"), ensure_ascii=False)
        word_count_tag = json.dumps(s.get("word_count_tag"), ensure_ascii=False)
        tempo_tag = json.dumps(s.get("tempo_tag"), ensure_ascii=False)
        end_boundary_tag = json.dumps(s.get("end_boundary_tag"), ensure_ascii=False)
        pause_after_tag = json.dumps(s.get("pause_after_tag"), ensure_ascii=False)
        repeat_flag = json.dumps(s.get("repeat_flag"), ensure_ascii=False)
        stress_profile = json.dumps(s.get("stress_profile"), ensure_ascii=False)
        secondary_label_mode = json.dumps(s.get("secondary_label_mode"), ensure_ascii=False)
        frame_state_tag = json.dumps(s.get("frame_state_tag"), ensure_ascii=False)
        speaker_stability_tag = json.dumps(s.get("speaker_stability_tag"), ensure_ascii=False)
        strong_stress_tokens = json.dumps(s.get("strong_stress_tokens", []), ensure_ascii=False)
        strong_boundary_tokens = json.dumps(s.get("strong_boundary_tokens", []), ensure_ascii=False)

        lines.append(f"{indent}{{")
        lines.append(
            f'{indent}  "segment_id": {segment_id},"start": {start},"end": {end},'
            f'"segment_text": {segment_text},"duration_tag": {duration_tag},"word_count_tag": {word_count_tag},'
        )
        lines.append(
            f'{indent}  "tempo_tag": {tempo_tag},"end_boundary_tag": {end_boundary_tag},'
            f'"pause_after_tag": {pause_after_tag},"repeat_flag": {repeat_flag},'
            f'"stress_profile": {stress_profile},"secondary_label_mode": {secondary_label_mode},'
            f'"frame_state_tag": {frame_state_tag},"speaker_stability_tag": {speaker_stability_tag},'
        )
        lines.append(
            f'{indent}  "strong_stress_tokens": {strong_stress_tokens},"strong_boundary_tokens": {strong_boundary_tokens}'
        )
        lines.append(f"{indent}}}{',' if i < len(segment_level) - 1 else ''}")
    lines.append("]")
    return "\n".join(lines)


def indent_block(s: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line else line for line in s.splitlines())


def write_result_pretty(result: Dict[str, Any], out_path: str) -> None:
    # Keep output readable but compact: word_level is custom 2-line-per-item,
    # other fields use normal JSON pretty-print.
    global_tags = result.get("global_tags", {})
    word_level = result.get("word_level", [])
    segment_level = result.get("segment_level", [])

    parts: List[str] = ["{"]  # build a JSON object manually
    # global_tags: compact single line, like:
    # "duration_tag": "very_long","word_count_tag": "very_many",...
    gt_compact = json.dumps(global_tags, ensure_ascii=False, separators=(",", ": "))
    parts.append(f'  "global_tags": {gt_compact},')

    wl = dumps_word_level_compact(word_level, indent="  ")
    parts.append('  "word_level": ' + indent_block(wl, 2).lstrip() + ",")

    sl = dumps_segment_level_compact(segment_level, indent="  ")
    parts.append('  "segment_level": ' + indent_block(sl, 2).lstrip())
    parts.append("}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def find_json_files(root: str) -> List[str]:
    results: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(".json"):
                results.append(os.path.join(dirpath, name))
    results.sort()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Stage 1 acoustic-observation JSON files into HEAR's "
            "global, word, and segment evidence representation."
        )
    )
    parser.add_argument(
        "--input-root",
        help="Stage 1 input_for_model directory (default: RAW_OBSERVATION_ROOT)",
    )
    parser.add_argument(
        "--output-root",
        help="Stage 2 evidence directory (default: EVIDENCE_ROOT)",
    )
    parser.add_argument('--measurement-policy', choices=['legacy', 'exclude_unvalidated_perturbation_v1'], default='legacy', help='Versioned policy; excludes whole-utterance jitter/shimmer and their composite verdict from judge evidence while retaining Stage-1 observations.')
    parser.add_argument('--global-policy', choices=['legacy', 'descriptive_global_v2'], default='legacy', help='Versioned descriptive global summaries without quality thresholds.')
    parser.add_argument('--reliability-policy', choices=['none', 'reliability_conflict_v1'], default='none', help='Add provenance and conflict metadata without changing measurements.')
    args = parser.parse_args()

    hear_root = os.environ.get("HEAR_ROOT", "").strip()
    data_root = os.environ.get("DATA_ROOT", "").strip()
    if not data_root and hear_root:
        data_root = os.path.join(hear_root, "data")

    input_root = (args.input_root or os.environ.get("RAW_OBSERVATION_ROOT", "")).strip()
    if not input_root and data_root:
        input_root = os.path.join(data_root, "pipeline_runs", "input_for_model")

    output_root = (
        args.output_root
        or os.environ.get("EVIDENCE_ROOT", "").strip()
        or os.environ.get("TAGGED_JSON_ROOT", "").strip()
    )
    if not output_root and data_root:
        output_root = os.path.join(data_root, "evidence")

    if not input_root:
        raise SystemExit("Set RAW_OBSERVATION_ROOT or HEAR_ROOT/DATA_ROOT (see config.env)")
    if not output_root:
        raise SystemExit("Set EVIDENCE_ROOT or HEAR_ROOT/DATA_ROOT (see config.env)")

    if not os.path.isdir(input_root):
        raise SystemExit(f"Stage 1 observation JSON directory not found: {input_root}")

    os.makedirs(output_root, exist_ok=True)

    json_files = find_json_files(input_root)
    if not json_files:
        raise SystemExit(f"No JSON files found under {input_root}")

    failed = 0
    for path in json_files:
        rel = os.path.relpath(path, input_root)
        try:
            result = analyse_single_file(path)
            if args.measurement_policy == 'exclude_unvalidated_perturbation_v1':
                from measurement_policy import apply_measurement_policy
                result = apply_measurement_policy(result)
            if args.global_policy == 'descriptive_global_v2':
                from global_policy import apply_global_policy
                with open(path, encoding='utf-8') as raw_file:
                    result = apply_global_policy(result, json.load(raw_file))
            if args.reliability_policy == 'reliability_conflict_v1':
                from reliability_policy import apply_reliability_policy
                result = apply_reliability_policy(result)
            out_path = os.path.join(output_root, rel)
            out_dir = os.path.dirname(out_path)
            os.makedirs(out_dir, exist_ok=True)
            write_result_pretty(result, out_path)
        except Exception as e:
            # Continue with other files on per-file errors
            failed += 1
            out_path = os.path.join(output_root, rel)
            out_dir = os.path.dirname(out_path)
            os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"error": str(e)}, f, ensure_ascii=False, indent=2)

    completed = len(json_files) - failed
    print(f"Saved {completed} evidence file(s) under {output_root}; {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


