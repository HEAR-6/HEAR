"""Recompute SpeakBench and S2S-Arena methods from saved pairwise decisions; no inference."""
from __future__ import annotations
import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np
from fusion import Fusion, VALUES

DEFAULT_DATA = Path(__file__).resolve().parents[3] / 'evaluation_results'
DEFAULT_LABELS = Path(__file__).resolve().parents[3] / 'datasets'
DIMS = ('content', 'voice_quality', 'paralinguistics')
CONDITIONS = ('trace_baseline', 'audio_only', 'hear')
IDENTITIES = {
    'trace_baseline': ('TRACE', 'Qwen3-Omni-Thinking'),
    'audio_only': ('Audio-only', 'Gemini-3.5-Flash'),
    'hear': ('HEAR', 'Gemini-3.5-Flash'),
}
EXPECTED_N = {'speakbench': 497, 's2sarena': 314}
BOOTSTRAP_SEEDS = {'speakbench': 20260924, 's2sarena': 20260925}


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def summarize(data_dir, labels_root=None, dataset=None):
    if dataset is not None and dataset not in EXPECTED_N:
        raise ValueError('Unsupported dataset: ' + dataset)
    fusion = Fusion()
    report = {}
    for ds, n in EXPECTED_N.items():
        if dataset is not None and ds != dataset:
            continue
        labels = {}
        predictions = {condition: {} for condition in CONDITIONS}
        legacy_labels = data_dir / ds / 'labels.csv'
        label_path = labels_root / ds / 'labels.csv' if labels_root else (
            legacy_labels if legacy_labels.is_file() else DEFAULT_LABELS / ds / 'labels.csv')
        for row in read_rows(label_path):
            pair_id = row['pair_id']
            if row['dataset'] != ds or pair_id in labels:
                raise ValueError('Unexpected dataset or duplicate labeled pair: ' + ds)
            if not all(row[d] in VALUES for d in DIMS + ('overall',)):
                raise ValueError('Invalid human label.')
            labels[pair_id] = row
        for row in read_rows(data_dir / ds / 'predictions.csv'):
            condition, pair_id = row['condition'], row['pair_id']
            if row['dataset'] != ds or condition not in CONDITIONS or pair_id in predictions[condition]:
                raise ValueError('Unexpected dataset, condition or duplicate prediction: ' + ds)
            if (row['method'], row['model']) != IDENTITIES[condition]:
                raise ValueError('Method/model does not match the paper condition: ' + condition)
            if not all(row[d] in VALUES for d in DIMS + ('overall',)):
                raise ValueError('Invalid model decision.')
            overall = fusion.fuse(ds, content=row['content'], vq=row['voice_quality'], para=row['paralinguistics'])
            if overall != row['overall']:
                raise ValueError('Overall decision differs from official TRACE fusion.')
            predictions[condition][pair_id] = row
        ids = sorted(labels, key=int)
        if len(ids) != n or any(set(rows) != set(ids) for rows in predictions.values()):
            raise ValueError(ds + ': incomplete pair coverage')
        if ds == 's2sarena' and any(predictions['hear'][i]['content'] != predictions['audio_only'][i]['content'] for i in ids):
            raise ValueError('S2S HEAR must use the audio-only Content decision.')
        result = {'n': n, 'conditions': {}}
        matches = {}
        for condition in CONDITIONS:
            rows = predictions[condition]
            correct = {d: sum(rows[i][d] == labels[i][d] for i in ids) for d in DIMS + ('overall',)}
            matches[condition] = np.asarray([rows[i]['overall'] == labels[i]['overall'] for i in ids], dtype=float)
            method, model = IDENTITIES[condition]
            result['conditions'][condition] = {
                'method': method, 'model': model,
                'correct': correct, 'accuracy': {d: count / n for d, count in correct.items()},
                'overall_prediction_distribution': dict(collections.Counter(rows[i]['overall'] for i in ids)),
            }
        diff = matches['hear'] - matches['audio_only']
        seed, repeats = BOOTSTRAP_SEEDS[ds], 10000
        rng = np.random.default_rng(seed)
        boot = diff[rng.integers(0, n, (repeats, n))].mean(axis=1)
        result['paired_hear_minus_audio_only'] = {
            'delta': float(diff.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist(),
            'seed': seed, 'bootstrap_repeats': repeats,
        }
        report[ds] = result
    return report


def main(default_dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA,
                        help='Directory containing speakbench/ and s2sarena/ result folders.')
    parser.add_argument('--labels-root', type=Path,
                        help='Directory containing dataset label folders; defaults to datasets/. Labels alongside custom predictions are also supported.')
    parser.add_argument('--dataset', choices=list(EXPECTED_N), default=default_dataset,
                        help='Recompute one dataset; the shared entry point defaults to both.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = summarize(args.data_dir, args.labels_root, args.dataset)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
