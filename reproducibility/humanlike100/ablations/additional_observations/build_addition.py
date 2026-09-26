#!/usr/bin/env python3
"""Compose an addition from existing fixed-no-pitch evidence and saved observations.

This deterministic step does not extract tools or run a model.
"""
import argparse
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'configurations.json'


def compose(base, tools, variant, config):
    if variant not in config['variants']:
        matches = [v for v in config['variants'].values() if v['group'] == variant]
        if len(matches) != 1:
            raise ValueError('Unknown additional-observation variant: ' + variant)
        group = matches[0]
    else:
        group = config['variants'][variant]
    evidence = copy.deepcopy(base)
    observations = evidence.setdefault('tool_observations', {})
    if 'added_step1_tools' in observations:
        raise ValueError('Supply fixed_no_pitch base evidence without an existing addition.')
    observations['added_step1_tools'] = {
        'group': group['group'],
        'measurements': {name: copy.deepcopy(tools[name]) for name in group['tools']},
        'selection_policy': 'label_free',
        'base_evidence': 'fixed_no_pitch',
    }
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Existing fixed_no_pitch evidence JSON.')
    parser.add_argument('--observations', type=Path, required=True, help='Saved observation JSON with a top-level tools mapping.')
    parser.add_argument('--variant', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output filename to preserve existing evidence.')
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    base = json.loads(args.base.read_text(encoding='utf-8-sig'))
    tools = json.loads(args.observations.read_text(encoding='utf-8-sig'))['tools']
    evidence = compose(base, tools, args.variant, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
