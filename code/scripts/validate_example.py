#!/usr/bin/env python3
"""Validate the tracked one-record HEAR interface example."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "example"


def load_object(name: str) -> dict:
    path = EXAMPLE / name
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def require_keys(name: str, value: dict, keys: set[str]) -> None:
    missing = sorted(keys - value.keys())
    if missing:
        raise ValueError(f"{name} is missing keys: {missing}")


def main() -> int:
    target_text = (EXAMPLE / "target_text.txt").read_text(encoding="utf-8").strip()
    if not target_text:
        raise ValueError("example/target_text.txt is empty")

    raw = load_object("raw_observation.json")
    require_keys(
        "raw_observation.json",
        raw,
        {
            "duration",
            "transcription",
            "alignment",
            "breath_detection",
            "audio_classification",
            "speaker_stability_ecapa",
            "acoustic_features",
        },
    )
    evidence = load_object("evidence.json")
    require_keys(
        "evidence.json",
        evidence,
        {"global_tags", "word_level", "segment_level"},
    )
    if set(evidence) != {"global_tags", "word_level", "segment_level"}:
        raise ValueError("evidence.json must have exactly global/word/segment levels")
    require_keys(
        "evidence.json global_tags",
        evidence["global_tags"],
        {
            "rt60_tag",
            "jitter_tag",
            "shimmer_tag",
            "hnr_tag",
            "pitch_variation_tag",
            "mfcc_variation_tag",
            "acoustic_realism_tag",
            "speaker_stability_tag",
        },
    )
    if any("speaker_stability_tag" not in segment for segment in evidence["segment_level"]):
        raise ValueError("each segment must contain speaker_stability_tag")

    result = load_object("evaluation_result.json")
    require_keys(
        "evaluation_result.json",
        result,
        {"evaluations", "overall_human_likeness"},
    )
    if not isinstance(result["evaluations"], list) or len(result["evaluations"]) != 8:
        raise ValueError("evaluation_result.json must contain eight dimension evaluations")

    print(
        "Example valid: target text + Stage 1 observation + Stage 2 evidence "
        "+ eight-dimension Stage 3 result"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
