"""Render an executed TRACE task prompt offline from a user-supplied row JSON."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_prompt(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prompts_audio_only = load_prompt('hear_audio_only_prompt', HERE / 'audio_only_prompt.py')
prompts_speakbench = load_prompt('hear_speakbench_prompt', HERE.parents[1] / 'speakbench/prompt.py')
prompts_s2sarena = load_prompt('hear_s2sarena_prompt', HERE.parents[1] / 's2sarena/prompt.py')


def render(row: dict, dataset: str, condition: str) -> str:
    if condition == 'audio_only':
        return prompts_audio_only.trace_audio_only_prompt(row)
    if dataset == 'speakbench':
        return prompts_speakbench.prompt_text(row, 'routed_evidence_v2')
    if dataset == 's2sarena':
        return prompts_s2sarena.prompt(row, prompts_s2sarena.routed_evidence)
    raise ValueError(f'Unsupported dataset: {dataset}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['speakbench', 's2sarena'], required=True)
    parser.add_argument('--condition', choices=['audio_only', 'hear'], required=True)
    parser.add_argument('--row', type=Path, required=True,
                        help='JSON with instruction_text, and evidence_a/evidence_b local paths for HEAR')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = render(json.loads(args.row.read_text(encoding='utf-8')), args.dataset, args.condition)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
