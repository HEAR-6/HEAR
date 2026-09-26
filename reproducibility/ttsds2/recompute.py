"""Recompute TTSDS2 system-level correlations from final CSV predictions."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

DEFAULT_DATA = Path(__file__).resolve().parents[2] / 'evaluation_results/ttsds2'
DEFAULT_LABELS = Path(__file__).resolve().parents[2] / 'datasets/ttsds2/labels.csv'
DOMAINS = ('Clean', 'Noisy', 'Wild', 'Kids')


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def correlations(prediction, human):
    if len(prediction) < 3 or len(set(prediction)) < 2 or len(set(human)) < 2:
        raise ValueError('Correlation requires at least three rows and nonconstant scores.')
    return {'n': len(prediction), 'r': float(pearsonr(prediction, human).statistic),
            'rho': float(spearmanr(prediction, human).statistic)}


def system_correlations(samples, labels, scores):
    grouped = collections.defaultdict(list)
    for sample in samples:
        grouped[labels[sample]['system']].append(sample)
    means = []
    for system, ids in sorted(grouped.items()):
        means.append({'system': system, 'n': len(ids),
                      'prediction': float(np.mean([scores[i] for i in ids])),
                      'human_mos': float(np.mean([labels[i]['human_mos'] for i in ids]))})
    metrics = correlations([r['prediction'] for r in means], [r['human_mos'] for r in means])
    return metrics, means


def summarize(data_dir, labels_path=None):
    labels_path = labels_path or (data_dir / 'labels.csv' if (data_dir / 'labels.csv').is_file() else DEFAULT_LABELS)
    labels = {}
    for row in read_rows(labels_path):
        sample = row['sample']
        if not sample or sample in labels or row['domain'] not in DOMAINS or not row['system']:
            raise ValueError('Duplicate or invalid labeled sample.')
        mos = float(row['human_mos'])
        if not math.isfinite(mos) or not 1 <= mos <= 5:
            raise ValueError('Human MOS must be finite and within 1–5.')
        labels[sample] = dict(row, human_mos=mos)
    if len(labels) != 460 or len({r['system'] for r in labels.values()}) != 20:
        raise ValueError('Expected the 460-utterance, 20-system paper evaluation set.')
    if {r['domain'] for r in labels.values()} != set(DOMAINS):
        raise ValueError('Incomplete domain coverage.')
    predictions = collections.defaultdict(dict)
    for row in read_rows(data_dir / 'predictions.csv'):
        sample, model, method = row['sample'], row['model'], row['method']
        if sample not in labels or not model or not method:
            raise ValueError('Unknown sample or missing model/method.')
        label = labels[sample]
        if row['domain'] != label['domain'] or row['system'] != label['system']:
            raise ValueError('Prediction metadata differs from its human label.')
        scores = predictions[(model, method)]
        if sample in scores:
            raise ValueError('Duplicate prediction within one model/method.')
        value = float(row['score'])
        if not math.isfinite(value):
            raise ValueError('Prediction must be finite.')
        scores[sample] = value
    if not predictions:
        raise ValueError('No prediction methods found.')
    ids = sorted(labels)
    results = []
    for (model, method), scores in sorted(predictions.items()):
        if set(scores) != set(labels):
            raise ValueError(f'{model}/{method}: incomplete utterance coverage.')
        pooled, means = system_correlations(ids, labels, scores)
        domains = {}
        for domain in DOMAINS:
            domain_ids = [i for i in ids if labels[i]['domain'] == domain]
            metrics, _ = system_correlations(domain_ids, labels, scores)
            domains[domain] = dict(metrics, utterances=len(domain_ids))
        results.append({'model': model, 'method': method, 'utterances': len(ids),
                        'pooled_system': pooled, 'domain_system': domains,
                        'domain_macro_mean': {key: float(np.mean([d[key] for d in domains.values()]))
                                              for key in ('r', 'rho')},
                        'utterance': correlations([scores[i] for i in ids],
                                                  [labels[i]['human_mos'] for i in ids]),
                        'pooled_system_means': means})
    return {'samples': len(labels), 'systems': 20,
            'aggregation': 'Unweighted utterance means within each system; pooled across domains.',
            'results': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA,
                        help='Directory containing predictions.csv.')
    parser.add_argument('--labels', type=Path,
                        help='Human label CSV; defaults to datasets/ttsds2/labels.csv. A labels.csv in --data-dir is also supported.')
    args = parser.parse_args()
    print(json.dumps(summarize(args.data_dir, args.labels), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
