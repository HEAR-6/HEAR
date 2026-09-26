"""Archived output validation with local fusion lookup; no inference.
Only imports, the v4 function name, and its extractor reference were adapted.
"""
from __future__ import annotations
import json
from fusion import Fusion
PAIR_VALUES = VALUES = {"1", "2", "both_good", "both_bad"}


def extract_objects(text: str) -> list[dict]:
    decoder = json.JSONDecoder()
    objects = []
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            objects.append(payload)
    if not objects:
        raise ValueError("missing_json_object")
    return objects


def parse_trace(text: str, dataset: str) -> dict:
    objects = extract_objects(text)
    required = {"content", "voice_quality", "paralinguistics"}
    payload = next((obj for obj in reversed(objects) if required <= set(obj)), objects[-1])
    parsed = {name: str(payload.get(name, "")).strip() for name in ("content", "voice_quality", "paralinguistics")}
    if any(value not in PAIR_VALUES for value in parsed.values()):
        raise ValueError(f"invalid_pair_values:{parsed}")
    reasoning = str(payload.get("reasoning", "")).strip()
    if not reasoning:
        raise ValueError("missing_reasoning")
    parsed["reasoning"] = reasoning
    rule = "speakbench" if dataset == "speakbench_hcot" else "s2sarena"
    parsed["fused_rating"] = Fusion().fuse(rule=rule, content=parsed["content"], para=parsed["paralinguistics"], vq=parsed["voice_quality"])
    return parsed


def parse_voice_only(text: str):
    objects = extract_objects(text)
    required = {"voice_quality", "paralinguistics"}
    payload = next((obj for obj in reversed(objects) if required <= set(obj)), objects[-1])
    if set(payload) != {"reasoning", "voice_quality", "paralinguistics"}:
        raise ValueError(f"unexpected_keys:{sorted(payload)}")
    result = {name: str(payload[name]).strip() for name in required}
    if any(value not in VALUES for value in result.values()):
        raise ValueError(f"invalid_values:{result}")
    result["reasoning"] = str(payload["reasoning"]).strip()
    if not result["reasoning"]:
        raise ValueError("missing_reasoning")
    return result
