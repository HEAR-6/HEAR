#!/usr/bin/env python3
"""Recompute the matched SpeechJudge-Eval results without audio or models."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

CONDITIONS = ('audio_only', 'hear')
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELS = ROOT / 'datasets/speechjudge/labels.csv'


def preference(a, b):
    return 'A' if a > b else 'B' if b > a else 'Tie'


def wilson(wins, n, z=1.95996398454):
    p = wins / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [center - half, center + half]


def metric(predictions, pairs):
    ids = sorted(pairs, key=int)
    assert set(predictions) == set(ids), 'Incomplete prediction coverage'
    wins = sum(predictions[i] == pairs[i]['human_preference'] for i in ids)
    ties = sum(predictions[i] == 'Tie' for i in ids)
    groups = {}
    for field in ('subset', 'language_setting'):
        for value in sorted({pairs[i][field] for i in ids}):
            selected = [i for i in ids if pairs[i][field] == value]
            w = sum(predictions[i] == pairs[i]['human_preference'] for i in selected)
            t = sum(predictions[i] == 'Tie' for i in selected)
            groups[f'{field}:{value}'] = {
                'n': len(selected), 'strict_accuracy': w / len(selected),
                'ties': t, 'tie_rate': t / len(selected),
            }
    return {'n_pairs': len(ids), 'wins': wins, 'ties': ties, 'tie_rate': ties / len(ids),
            'strict_accuracy': wins / len(ids), 'strict_accuracy_wilson95': wilson(wins, len(ids)),
            'groups': groups}


def paired_delta(first, second, pairs):
    ids = sorted(pairs, key=int)
    delta = np.asarray([int(second[i] == pairs[i]['human_preference']) -
                        int(first[i] == pairs[i]['human_preference']) for i in ids], dtype=float)
    rng = np.random.default_rng(20260921)
    boot = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(axis=1)
    return {'n_pairs': len(ids), 'strict_accuracy_delta_second_minus_first': float(delta.mean()),
            'paired_bootstrap_ci95': np.quantile(boot, [.025, .975]).tolist(),
            'bootstrap_unit': 'pair', 'bootstraps': 5000}


def compute(data_dir, labels=None):
    labels = labels or (data_dir / 'labels.csv' if (data_dir / 'labels.csv').is_file() else DEFAULT_LABELS)
    with labels.open(encoding='utf-8-sig', newline='') as stream:
        pair_rows = list(csv.DictReader(stream))
    with (data_dir / 'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
        valid = list(csv.DictReader(stream))
    pairs = {r['pair_id']: r for r in pair_rows}
    if len(pairs) != len(pair_rows) or len(pairs) != 1000:
        raise ValueError('Expected exactly 1000 unique labeled pairs.')
    if any(r['human_preference'] not in ('A', 'B') for r in pair_rows):
        raise ValueError('Invalid human preference.')
    predictions = {c: {} for c in CONDITIONS}
    for row in valid:
        condition, pair_id = row['condition'], row['pair_id']
        if row['model'] != 'Qwen3-Omni-Thinking':
            raise ValueError('SpeechJudge predictions must identify Qwen3-Omni-Thinking.')
        if condition not in CONDITIONS or pair_id not in pairs or pair_id in predictions[condition]:
            raise ValueError('Invalid or duplicate condition/pair prediction.')
        a, b = float(row['a_score']), float(row['b_score'])
        if not all(v.is_integer() and 1 <= v <= 10 for v in (a, b)):
            raise ValueError('Expected integer A/B scores on the 1-10 scale.')
        if row['preference'] != preference(a, b):
            raise ValueError('Saved preference does not match A/B scores.')
        predictions[condition][pair_id] = row['preference']
    if len(valid) != 2000 or any(set(v) != set(pairs) for v in predictions.values()):
        raise ValueError('Both conditions must cover all 1000 pairs.')
    return {
        'dataset': 'SpeechJudge-Eval', 'model': 'Qwen3-Omni-Thinking', 'pair_count': 1000,
        'protocol': 'first valid output per pair and condition',
        'tie_policy': 'ties count as incorrect for strict accuracy',
        'conditions': {c: metric(predictions[c], pairs) for c in CONDITIONS},
        'paired_hear_minus_audio_only': paired_delta(predictions['audio_only'], predictions['hear'], pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'evaluation_results/speechjudge',
                        help='Directory containing predictions.csv.')
    parser.add_argument('--labels', type=Path,
                        help='Human label CSV; defaults to datasets/speechjudge/labels.csv. A labels.csv in --data-dir is also supported.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true', help='Validate coverage and score/preference consistency while recomputing.')
    args = parser.parse_args()
    report = compute(args.data_dir, args.labels)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for condition in CONDITIONS:
        item = report['conditions'][condition]
        print(f"{condition}: {item['strict_accuracy']:.3f} ({item['wins']}/{item['n_pairs']})")
    print('Validated 1000 pairs and 2000 final predictions; ties are incorrect.')
    print('Paired gain/CI:', report['paired_hear_minus_audio_only'])


if __name__ == '__main__':
    main()
