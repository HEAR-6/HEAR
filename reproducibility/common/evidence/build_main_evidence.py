"""Apply the paper's frozen Stage-2 rules and main field exclusions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage2_rules import analyse_single_file

ROOT = Path(__file__).resolve().parent


def remove_fields(value, excluded):
    if isinstance(value, dict):
        return {k: remove_fields(v, excluded) for k, v in value.items() if k not in excluded}
    if isinstance(value, list):
        return [remove_fields(v, excluded) for v in value]
    return value


def build(input_path):
    excluded = set(json.loads((ROOT / "main_field_exclusions.json").read_text(
        encoding="utf-8-sig"))["removed_recursive_keys"])
    return remove_fields(analyse_single_file(str(input_path)), excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Wrote main-configuration evidence to {args.output}")


if __name__ == "__main__":
    main()
