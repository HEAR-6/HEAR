"""Recompute the paper's Humanlike-100 TRACE scalar correlations without inference."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def correlation(predictions, target):
    return {'n': len(predictions), 'pearson': float(pearsonr(predictions, target).statistic),
            'spearman': float(spearmanr(predictions, target).statistic)}


def check_correlation(actual, expected):
    if actual['n'] != expected['n'] or any(abs(actual[k] - expected[k]) > 1e-12 for k in ('pearson', 'spearman')):
        raise ValueError('Correlation differs from source summary; inspect label alignment')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=ROOT / 'datasets/humanlike100/mean_scores.csv')
    parser.add_argument('--predictions', type=Path,
                        default=ROOT / 'evaluation_results/humanlike100/predictions/trace.csv')
    parser.add_argument('--mapping', choices=['paper', 'semantic'], default='paper')
    args = parser.parse_args()
    label_rows = read_csv(args.labels)
    labels = {r['audio_id']: r for r in label_rows}
    config = json.loads((HERE / 'configuration.json').read_text(encoding='utf-8'))
    expected_hash = config['executed_plan']['prompt_file_sha256']['humanlike100_trace_adaptation']
    if hashlib.sha256((HERE / 'prompt.txt').read_bytes()).hexdigest() != expected_hash:
        raise ValueError('Humanlike-100 frozen prompt mismatch')
    rows = read_csv(args.predictions)
    ids = {r['audio_id'] for r in rows}
    if len(rows) != 100 or len(ids) != 100 or len(label_rows) != 100 or ids != set(labels):
        raise ValueError('Expected the same 100 unique Humanlike-100 prediction and label IDs')
    if any(r['model'].lower() != 'gemini-2.5-flash' or r['valid_repeats'] != '3' for r in rows):
        raise ValueError('Expected Gemini-2.5-Flash means of three valid outputs')
    overall = [float(r['score']) for r in rows]
    if not all(math.isfinite(score) and 1 <= score <= 5 for score in overall):
        raise ValueError('Mean scores must be finite and on the 1-5 scale')
    mapping = config['paper_human_columns']
    reference = config['reference_metrics']['humanlike100_trace_adaptation']
    scalar = {}
    for dimension, column in mapping.items():
        target = [float(labels[r['audio_id']][column]) for r in rows]
        scalar[dimension] = correlation(overall, target)
        check_correlation(scalar[dimension], reference['scalar_dimensions'][dimension])
    if args.mapping == 'semantic':
        for dimension, column in {'Paralinguistic Cues': 'non_lexical_sounds',
                                  'Non-lexical Vocal Sounds': 'paralinguistics'}.items():
            scalar[dimension] = correlation(overall, [float(labels[r['audio_id']][column]) for r in rows])
    result = {'humanlike100': {'model': 'Gemini-2.5-Flash', 'method': 'TRACE',
              'overall': scalar['overall'], 'mapping': args.mapping, 'dimensions': scalar,
              'scope': 'One overall scalar per audio, averaged over three valid responses; reused against each human target.'}}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
