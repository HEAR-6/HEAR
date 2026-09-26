"""Executed prompt/routing functions extracted from the archived HEAR runner.
No API client is imported.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter


def routed_evidence(path: str) -> dict:
    """Route fixed_no_pitch evidence with a dedicated Voice Quality audit.

    This label-blind mapping groups raw observations by the audible phenomenon
    they may corroborate and removes source identity, transcript text, generic
    scene labels, and pitch/F0 fields.
    """
    raw = json.loads(Path(path).read_text())
    global_tags = raw.get("global_tags") or {}
    tools = raw.get("tool_observations") or {}
    acoustic = tools.get("acoustic_features") or {}
    librosa = acoustic.get("librosa") or {}
    praat = acoustic.get("praat") or {}
    time_domain = librosa.get("time_domain") or {}
    frequency_domain = librosa.get("frequency_domain") or {}
    coefficients = (librosa.get("mfcc") or {}).get("coefficients") or []
    ecapa = tools.get("speaker_stability_ecapa") or {}
    adjacent = ecapa.get("adjacent_similarities") or []

    word_timing = []
    for index, item in enumerate(raw.get("word_level") or []):
        word_timing.append({
            "index": index,
            "start": item.get("start"), "end": item.get("end"),
            "duration_tag": item.get("duration_tag"),
            "stress_tag": item.get("stress_tag"),
            "boundary_tag": item.get("boundary_tag"),
            "gap_after_tag": item.get("gap_after_tag"),
            "repeat_with_next": item.get("repeat_with_next"),
            "segment_break": item.get("segment_break"),
        })
    segments = []
    voice_segments = []
    for item in raw.get("segment_level") or []:
        segments.append({
            "segment_id": item.get("segment_id"),
            "start": item.get("start"), "end": item.get("end"),
            "duration_tag": item.get("duration_tag"),
            "word_count_tag": item.get("word_count_tag"),
            "tempo_tag": item.get("tempo_tag"),
            "end_boundary_tag": item.get("end_boundary_tag"),
            "pause_after_tag": item.get("pause_after_tag"),
            "repeat_flag": item.get("repeat_flag"),
            "stress_profile": item.get("stress_profile"),
            "speaker_stability_tag": item.get("speaker_stability_tag"),
        })
        voice_segments.append({
            "segment_id": item.get("segment_id"),
            "start": item.get("start"), "end": item.get("end"),
            "frame_state_tag": item.get("frame_state_tag"),
            "speaker_stability_tag": item.get("speaker_stability_tag"),
        })
    frame_counts = dict(Counter(str(item.get("frame_state_tag")) for item in voice_segments
                                if item.get("frame_state_tag") is not None))
    stability_counts = dict(Counter(str(item.get("speaker_stability_tag")) for item in voice_segments
                                    if item.get("speaker_stability_tag") is not None))
    stability_events = [item for item in voice_segments
                        if item.get("speaker_stability_tag") not in (None, "not_assessable")]
    frame_events = [item for item in voice_segments
                    if item.get("frame_state_tag") not in (None, "stable_speech_dominant")]
    event_cap = 48
    jitter = praat.get("jitter") or {}
    shimmer = praat.get("shimmer") or {}
    hnr = praat.get("hnr_db", global_tags.get("hnr_db"))
    return {
        "content": {
            "observations": None,
            "policy": "HEAR acoustic evidence is unavailable for Content; judge Content only from the instruction and response audio.",
        },
        "voice_quality": {
            "decision_policy": [
                "Listen first for pronunciation and clarity, metallic or buzzy timbre, pops, clipping, reverberation, noise, local discontinuity, and abrupt unintended voice changes.",
                "Use a measurement only to corroborate the same audible event; a numerical difference alone never selects a winner.",
                "Raw jitter, shimmer, MFCC, spectral, energy, and embedding values have no universal better direction and are not quality scores.",
                "Do not infer real versus synthetic source, speaker identity, or a defect type that was not heard.",
            ],
            "measurement_coverage": {
                "segment_count": len(voice_segments),
                "adjacent_embedding_count": len(adjacent),
                "mfcc_coefficient_count": len(coefficients),
                "jitter_available": bool(jitter),
                "shimmer_available": bool(shimmer),
                "hnr_available": hnr is not None,
                "rt60_available": librosa.get("rt60_seconds", global_tags.get("rt60_seconds_estimate")) is not None,
            },
            "timbre_and_voice_continuity": {
                "adjacent_speaker_embedding_cosine_values": adjacent,
                "adjacent_speaker_embedding_cosine_summary": global_tags.get("adjacent_speaker_embedding_cosine"),
                "segment_speaker_stability_counts": stability_counts,
                "segment_speaker_stability_events": stability_events[:event_cap],
                "event_count": len(stability_events),
                "events_truncated": len(stability_events) > event_cap,
                "interpretation": "Embedding or segment changes are weak locators for an audible abrupt unintended timbre or voice change; short segments, expressive delivery, intended multiple voices, and noise can also change them.",
            },
            "local_acoustic_state": {
                "frame_state_counts": frame_counts,
                "non_stable_frame_events": frame_events[:event_cap],
                "event_count": len(frame_events),
                "events_truncated": len(frame_events) > event_cap,
                "interpretation": "Frame-state changes may locate transitions or weakened regions. They do not establish a pop, dropout, metallic artifact, or quality penalty unless the corresponding event is audible.",
            },
            "clarity_noise_and_recording": {
                "rms": time_domain.get("rms"),
                "zero_crossing_rate": time_domain.get("zcr"),
                "spectral_centroid_hz": frequency_domain.get("spectral_centroid_hz"),
                "spectral_rolloff_hz": frequency_domain.get("spectral_rolloff_hz"),
                "rt60_seconds": librosa.get("rt60_seconds", global_tags.get("rt60_seconds_estimate")),
                "interpretation": "These are recording descriptors, not intelligibility or quality scores. Use only when they support audible noise, excessive reverberation, clipping-like roughness, or loss of clarity.",
            },
            "periodicity_and_micro_variation": {
                "hnr_db": hnr,
                "jitter": jitter,
                "shimmer": shimmer,
                "interpretation": "Source-, language-, phonation-, and estimator-dependent measurements. Never map magnitude directly to naturalness; use only as secondary support for audible roughness, buzz, instability, or amplitude flutter.",
            },
            "spectral_timbre_texture": {
                "mfcc_coefficient_std_summary": global_tags.get("mfcc_coefficient_std_summary"),
                "mfcc_std_by_coefficient": [
                    {"index": item.get("index"), "std": item.get("std")} for item in coefficients
                ],
                "interpretation": "MFCC variation is descriptive and content dependent. It may support an audible timbre discontinuity but cannot independently indicate naturalness or clarity.",
            },
        },
        "paralinguistics": {
            "aligned_token_count": global_tags.get("aligned_token_count"),
            "aligned_tokens_per_second": global_tags.get("aligned_tokens_per_second"),
            "rate_unit": global_tags.get("rate_unit"),
            "word_stress_summary": global_tags.get("word_stress"),
            "word_boundary_summary": global_tags.get("word_boundary"),
            "detected_breath_intervals": global_tags.get("detected_breath_intervals"),
            "word_timing_without_text": word_timing,
            "segments_without_text_or_source_labels": segments,
        },
        "limitations": "Descriptive, uncalibrated observations. Null means unavailable. Absence of a listed defect is not evidence of high quality. Pitch/F0 is unavailable in fixed_no_pitch and must not be inferred from other fields.",
    }


def prompt(row, route):
    ea, eb = route(row["evidence_a"]), route(row["evidence_b"])
    ea = {"voice_quality": ea["voice_quality"], "paralinguistics": ea["paralinguistics"], "limitations": ea["limitations"]}
    eb = {"voice_quality": eb["voice_quality"], "paralinguistics": eb["paralinguistics"], "limitations": eb["limitations"]}
    return f'''Compare Response A and Response B for the spoken instruction below. The instruction audio and both response audios are supplied.

Instruction transcript (context only):
{row["instruction_text"]}

Evaluate exactly two dimensions. Do not evaluate or output Content.
1. Voice Quality: audible naturalness, pronunciation, discontinuities, metallic/buzzy artifacts, pops, echoes, unintended voice changes, noise, and recording quality.
2. Paralinguistics: audible emotion, tone, stress, rhythm, pauses, and compliance with explicit or implicit prosodic instructions.

Decision procedure for EACH dimension:
1. Listen first and independently decide whether A meets an acceptable bar and whether B meets it.
2. Use HEAR observations only to corroborate a material event you can hear. Measurements are uncalibrated and never determine a winner by themselves.
3. Output "both_good" only if BOTH responses independently meet the acceptable bar and neither is materially better.
4. Output "both_bad" if BOTH responses independently fail the acceptable bar and neither is materially better. A tie is not automatically "both_good".
5. Output "1" or "2" when one response is materially better, even if both are good or both are bad.

Never infer Content correctness, real/synthetic source, speaker identity, or an unobserved defect. Missing evidence is unknown, not evidence of high quality. Trust the audio whenever evidence conflicts with listening.

Response A routed HEAR evidence:
{json.dumps(ea, ensure_ascii=False, separators=(",", ":"))}

Response B routed HEAR evidence:
{json.dumps(eb, ensure_ascii=False, separators=(",", ":"))}

Return only JSON: {{"reasoning":"brief comparison","voice_quality":"1|2|both_good|both_bad","paralinguistics":"1|2|both_good|both_bad"}}'''
