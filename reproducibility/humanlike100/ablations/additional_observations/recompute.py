#!/usr/bin/env python3
"""Recompute the ten additional-observation rows from final prediction CSV files."""
from __future__ import annotations
import argparse
import collections
import csv
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[3] / 'evaluation_results/humanlike100/predictions'
spec = importlib.util.spec_from_file_location('hear_humanlike_numeric', HERE.parents[1] / 'recompute.py')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def compute(results, labels_path):
    labels = shared.read_labels(labels_path)
    config = json.loads((HERE / 'configurations.json').read_text(encoding='utf-8'))
    variants = {v['group']: v for v in config['variants'].values()}
    if len(variants) != 10:
        raise ValueError('Expected ten additional-observation variants.')
    grouped = {v: collections.defaultdict(dict) for v in variants}
    with (results / 'additional_observations.csv').open(encoding='utf-8-sig', newline='') as stream:
        for record in csv.DictReader(stream):
            variant, sample, repeat = record['condition'], record['sample'], int(record['repeat'])
            if variant not in variants or sample not in labels or repeat not in (1, 2, 3):
                raise ValueError('Unexpected condition, sample or repeat.')
            if repeat in grouped[variant][sample]:
                raise ValueError('Duplicate prediction.')
            score = float(record['overall'])
            if not score.is_integer() or not 1 <= score <= 5:
                raise ValueError('Expected integer overall scores on the 1-5 scale.')
            grouped[variant][sample][repeat] = score
    report = {}
    for variant, samples in grouped.items():
        if set(samples) != set(labels) or any(set(v) != {1, 2, 3} for v in samples.values()):
            raise ValueError('Expected exactly three valid predictions for all 100 samples: ' + variant)
        ids = sorted(samples, key=shared.sample_sort_key)
        means = [sum(samples[i].values()) / 3 for i in ids]
        report[variant] = {
            'paper_label': variants[variant]['paper_label'], 'samples': len(ids), 'valid_outputs': 300,
            'overall': shared.metrics(means, [labels[i]['overall_score'] for i in ids]),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=shared.DEFAULT_LABELS)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--check', action='store_true', help='Validate prediction coverage and scores while recomputing.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = compute(args.results, args.labels)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for item in report.values():
        overall = item['overall']
        print(f"{item['paper_label']}: {overall['pearson']:.3f}/{overall['spearman']:.3f} (n={overall['n']})")
    print('Validated 10 variants, 100 samples each, and 3000 valid outputs.')


if __name__ == '__main__':
    main()
