"""Recompute saved Auto-ATT correlations without inference or network access."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=ROOT / 'datasets/humanlike100/mean_scores.csv')
    parser.add_argument('--mapping', choices=['paper', 'semantic'], default='paper')
    args = parser.parse_args()
    config = json.loads((HERE / 'configuration.json').read_text(encoding='utf-8'))
    labels = {r['audio_id']: r for r in read_csv(args.labels)}
    rows = read_csv(ROOT / 'evaluation_results/humanlike100/predictions/auto_att.csv')
    ids = [r['audio_id'] for r in rows]
    if len(ids) != 100 or len(set(ids)) != 100 or not set(ids) <= labels.keys():
        raise ValueError('Expected 100 unique predictions with human labels')
    manifest = {r['audio_id']: r for r in read_csv(ROOT / 'datasets/humanlike100/audio_manifest.csv')}
    for row in rows:
        probabilities = [float(row[k]) for k in ('p_good', 'p_fair', 'p_bad')]
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
            raise ValueError('Invalid anchor probability')
        if abs(sum(probabilities) - 1) > 1e-6:
            raise ValueError('Anchor probabilities do not sum to one')
        # Saved HLS uses float32 arithmetic before rounding to six decimals.
        if abs(sum(p * w for p, w in zip(probabilities, (3, 2, 1))) - float(row['hls_score'])) > 1e-6:
            raise ValueError('Saved HLS is inconsistent with anchor probabilities')
        if ('Good', 'Fair', 'Bad')[probabilities.index(max(probabilities))] != row['predicted_category']:
            raise ValueError('Predicted category differs from the maximum anchor probability')
        if row['audio_sha256'] != manifest[row['audio_id']]['sha256']:
            raise ValueError('Audio fingerprint differs from the dataset manifest')
    if hashlib.sha256((HERE / 'prompt.txt').read_bytes()).hexdigest() != config['prompt_sha256']:
        raise ValueError('Frozen prompt hash mismatch')
    predictions = [float(r['hls_score']) for r in rows]
    metrics = {}
    for column, expected in config['reference_metrics_by_human_column'].items():
        target = [float(labels[r['audio_id']][column]) for r in rows]
        actual = {'n': len(rows), 'pearson': float(pearsonr(predictions, target).statistic),
                  'spearman': float(spearmanr(predictions, target).statistic)}
        if any(abs(actual[k] - expected[k]) > 1e-12 for k in ('pearson', 'spearman')):
            raise ValueError(f'Saved reference mismatch for {column}; inspect label alignment')
        metrics[column] = actual
    mapping = json.loads((HERE.parents[1] / 'dimension_mapping.json').read_text(encoding='utf-8'))
    semantic = mapping['semantic_mapping']
    selected = {**semantic, **mapping['paper_mapping']} if args.mapping == 'paper' else semantic
    print(json.dumps({'overall': metrics['overall_score'], 'by_human_column': metrics,
                      'mapping': args.mapping,
                      'dimensions': {k: metrics[v] for k, v in selected.items()},
                      'checks': {'audio_hashes': 100, 'probabilities': 100, 'prompt_hash': True}}, indent=2))


if __name__ == '__main__':
    main()
