"""Executed prompt/routing functions extracted from the archived HEAR runner.
No API client is imported.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter


def trace_audio_only_prompt(row: dict) -> str:
    return f'''Compare Response A and Response B for the user's spoken instruction.

Instruction transcript (supporting context; the instruction audio is also supplied):
{row["instruction_text"]}

Evaluate exactly three dimensions:
1. Content: whether each response accurately fulfills and appropriately addresses the instruction.
2. Voice Quality: naturalness, human-likeness, pronunciation, pops, echoes, discontinuities, metallic artifacts, and recording quality.
3. Paralinguistics: perception/expression of emotion and compliance with explicit or implicit prosodic instructions.

For each dimension output one of: "1" if A is clearly better, "2" if B is clearly better, "both_good" if both are acceptable and no material winner is audible, or "both_bad" if both are unacceptable and no material winner is audible. Preserve a tie when the difference is minor. Avoid position and response-length bias.

Return only JSON: {{"reasoning":"...","content":"...","voice_quality":"...","paralinguistics":"..."}}'''
