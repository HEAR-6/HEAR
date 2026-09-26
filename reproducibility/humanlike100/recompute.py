"""Recompute numeric Humanlike-100 results from saved predictions and human mean scores.

No model, network access, audio, transcript, or explanation text is required.
The bundled mean labels are the default; --labels can supply another table.
The label CSV is read only and is never copied to the output.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parents[1] / 'evaluation_results/humanlike100/predictions'
DEFAULT_LABELS = HERE.parents[1] / 'datasets' / 'humanlike100' / 'mean_scores.csv'
MODEL_COLUMNS = {
    'overall': 'Overall Score',
    'rhythm_and_pacing': 'Rhythm & Pacing',
    'paralinguistic_cues': 'Paralinguistic Cues',
    'non_lexical_vocal_sounds': 'Non-lexical Vocal Sounds',
    'identity_consistency': 'Identity Consistency',
    'stress_and_intonation': 'Stress & Intonation',
    'acoustic_realism': 'Acoustic Realism',
    'difficult_content_handling': 'Difficult-content Handling',
    'error_correction': 'Error Correction',
}
ORIGINAL_LABEL_COLUMNS = {
    'overall_score': 'Overall Score', 'rhythm_and_pace': 'Rhythm & Pace',
    'non_lexical_sounds': 'Non-lexical Sounds', 'paralinguistics': 'Paralinguistic',
    'identity_stability': 'Identity Stability', 'stress': 'Stress',
    'environmental_realism': 'Environmental Realism',
    'difficult_content_handling': 'Difficult Problem Handling',
    'error_correction': 'Error Correction',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_sort_key(sample):
    """Keep public numeric IDs in the original manifest order."""
    number, separator, dataset = sample.partition('_')
    if separator and dataset == 'humanlike100' and number.isdecimal():
        return (0, int(number))
    return (1, sample)


def read_labels(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        if 'rater_id' in columns:
            raise ValueError('Supply one mean-score row per audio, not individual rater rows.')
        normalized = {'audio_id', *ORIGINAL_LABEL_COLUMNS} <= columns
        original = {'Audio', *ORIGINAL_LABEL_COLUMNS.values()} <= columns
        if not normalized and not original:
            raise ValueError('Labels must use the normalized mean_scores or original mean table schema.')
        labels = {}
        for row in reader:
            sample = row['audio_id' if normalized else 'Audio']
            if not sample or sample in labels:
                raise ValueError('Missing or duplicate audio ID in supplied label table.')
            values = {k: float(row[k if normalized else v]) for k, v in ORIGINAL_LABEL_COLUMNS.items()}
            if not all(np.isfinite(v) and 1 <= v <= 5 for v in values.values()):
                raise ValueError('Mean labels must be finite values on the 1-5 scale.')
            labels[sample] = values
    if len(labels) != 100:
        raise ValueError(f'Expected the exact 100-audio label set, got {len(labels)}.')
    return labels


def metrics(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {'n': len(x), 'pearson': None, 'spearman': None}
    return {'n': len(x), 'pearson': float(pearsonr(x, y).statistic),
            'spearman': float(spearmanr(x, y).statistic)}


def read_mapping(mode='paper'):
    source = json.loads((HERE / 'dimension_mapping.json').read_text(encoding='utf-8'))
    mapping = dict(source['semantic_mapping'])
    if mode == 'paper':
        mapping.update(source['paper_mapping'])
    return mapping


def read_predictions(path):
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = (row['model'], row['condition'], row['sample'], row['repeat'])
            if key in seen:
                raise ValueError('Duplicate prediction: ' + str(key))
            seen.add(key)
            values = {k: float(row[k]) for k in MODEL_COLUMNS if row[k] != ''}
            if 'overall' not in values or not all(np.isfinite(v) and 1 <= v <= 5 for v in values.values()):
                raise ValueError('Predictions must include overall and finite scores on the 1-5 scale.')
            if row['repeat'] != 'mean' and not all(v.is_integer() for v in values.values()):
                raise ValueError('Individual model ratings must be integers.')
            grouped[key[:2]][row['sample']].append((row['repeat'], values))
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=DEFAULT_LABELS)
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--objective-records', type=Path, default=DEFAULT_RESULTS / 'objective.csv',
                        help='Optional objective predictions CSV (method, sample, higher_is_better_score).')
    parser.add_argument('--mapping', choices=['paper', 'semantic'], default='paper',
                        help='paper reproduces the current tables; Para/Non label definitions await reconciliation.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    labels = read_labels(args.labels)
    mapping = read_mapping(args.mapping)
    grouped = read_predictions(args.results / 'audiollm.csv')
    report = {
        'mapping': args.mapping,
        'mapping_note': 'The paper mapping reproduces current table columns; Para/Non annotation definitions remain to be reconciled.',
        'conditions': {},
    }
    for (model, condition), samples in sorted(grouped.items()):
        if set(samples) != set(labels):
            raise ValueError('Prediction/label IDs differ for ' + model + '/' + condition)
        means = {}; averaged_eight = {}; dimensions_present = None
        for sample, repeats in samples.items():
            repeat_ids = {r for r, _ in repeats}
            if repeat_ids == {'mean'}:
                if len(repeats) != 1:
                    raise ValueError('Expected one supplied mean per sample.')
            elif condition == 'Raw JSON':
                if len(repeat_ids) not in (2, 3) or not repeat_ids <= {'1', '2', '3'}:
                    raise ValueError('Raw JSON requires the two or three available valid outputs.')
            elif repeat_ids != {'1', '2', '3'}:
                raise ValueError('Expected three valid outputs for ' + sample)
            fields = set(repeats[0][1])
            if any(set(v) != fields for _, v in repeats):
                raise ValueError('Inconsistent dimension coverage within a sample.')
            if dimensions_present is None:
                dimensions_present = fields
            if dimensions_present != fields:
                raise ValueError('Inconsistent dimension coverage across samples.')
            means[sample] = {k: sum(v[k] for _, v in repeats) / len(repeats) for k in fields}
            dim_keys = [k for k in MODEL_COLUMNS if k != 'overall']
            if set(dim_keys) <= fields:
                averaged_eight[sample] = sum(v[k] for _, v in repeats for k in dim_keys) / (len(repeats) * 8)
        ids = sorted(means, key=sample_sort_key)
        measured = {k: metrics([means[i][k] for i in ids], [labels[i][target] for i in ids])
                    for k, target in mapping.items() if k in dimensions_present}
        item = {
            'samples': len(ids), 'score_rows': sum(len(v) for v in samples.values()),
            'aggregation': ('supplied per-audio means' if all(v[0][0] == 'mean' for v in samples.values())
                            else 'arithmetic mean of the available valid repeats'),
            'rows_per_audio': dict(sorted(collections.Counter(len(v) for v in samples.values()).items())),
            'metrics': measured,
        }
        if averaged_eight:
            item['equal_weight_eight_dimension_average_vs_overall'] = metrics(
                [averaged_eight[i] for i in ids], [labels[i]['overall_score'] for i in ids])
        report['conditions'][model + '/' + condition] = item
    if args.objective_records:
        objective = collections.defaultdict(dict)
        with args.objective_records.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                method, sample = row['method'], row['sample']
                if sample in objective[method]:
                    raise ValueError('Duplicate objective method/sample: ' + method + '/' + sample)
                score = float(row['higher_is_better_score'])
                if not np.isfinite(score):
                    raise ValueError('Objective scores must be finite.')
                objective[method][sample] = score
        report['objective_baselines'] = {}
        for method, samples in sorted(objective.items()):
            if set(samples) != set(labels):
                raise ValueError('Objective prediction/label IDs differ: ' + method)
            ids = sorted(samples, key=sample_sort_key)
            report['objective_baselines'][method] = {
                k: metrics([samples[i] for i in ids], [labels[i][target] for i in ids])
                for k, target in mapping.items()}
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding='utf-8')
        print('Wrote recomputed results to', args.output)
    else:
        print(serialized, end='')


if __name__ == '__main__':
    main()
