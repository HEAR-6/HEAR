"""Check the bundled Humanlike-100 audio, anonymous ratings, and mean scores.

Uses the Python standard library; reads files without generating reports.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
from pathlib import Path
import struct

SCORES = (
    'overall_score', 'rhythm_and_pace', 'stress', 'non_lexical_sounds',
    'paralinguistics', 'identity_stability', 'environmental_realism',
    'error_correction', 'difficult_content_handling',
)
PARTITIONS = {'real': 'human', 'generated': 'machine'}
RATERS = {f'rater_{i:02d}' for i in range(1, 11)}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def unique_rows(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {key}')
    return result


def wav_metadata(path):
    """Read available PCM/IEEE-float sample bytes, retaining original headers."""
    length = path.stat().st_size
    with path.open('rb') as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b'RIFF' or header[8:] != b'WAVE':
            raise ValueError(f'Unsupported WAV header: {path.name}')
        fmt = None
        data_bytes = 0
        oversized_data_header = False
        while True:
            header = stream.read(8)
            if not header:
                break
            if len(header) != 8:
                raise ValueError(f'Incomplete WAV chunk header: {path.name}')
            chunk, declared = struct.unpack('<4sI', header)
            available = min(declared, length - stream.tell())
            start = stream.tell()
            if chunk == b'fmt ':
                payload = stream.read(available)
                if len(payload) < 16:
                    raise ValueError(f'Incomplete WAV format: {path.name}')
                fmt = struct.unpack('<HHIIHH', payload[:16])
            elif chunk == b'data':
                data_bytes += available
                oversized_data_header |= declared > available
            stream.seek(start + declared + declared % 2)
    if not fmt or not data_bytes:
        raise ValueError(f'WAV format or samples missing: {path.name}')
    codec, channels, rate, _, block_align, bits = fmt
    if codec not in (1, 3, 65534) or min(channels, rate, block_align, bits) <= 0:
        raise ValueError(f'Unsupported WAV encoding: {path.name}')
    if data_bytes % block_align:
        raise ValueError(f'Incomplete WAV sample frame: {path.name}')
    return data_bytes / block_align / rate, rate, channels, oversized_data_header


def validate(root):
    manifest = unique_rows(read_csv(root / 'audio_manifest.csv'), 'audio_id')
    means = unique_rows(read_csv(root / 'mean_scores.csv'), 'audio_id')
    ratings = read_csv(root / 'ratings.csv')
    if len(manifest) != 100 or len(means) != 100 or len(ratings) != 1000:
        raise ValueError('Expected 100 audio/mean rows and 1,000 individual-rating rows')
    if set(manifest) != set(means):
        raise ValueError('Audio and mean-score sample IDs differ')
    if set(manifest) != {f'{i}_humanlike100' for i in range(1, 101)}:
        raise ValueError('Expected public sample IDs 1_humanlike100 through 100_humanlike100')
    grouped = defaultdict(dict)
    for row in ratings:
        sample, rater = row['audio_id'], row['rater_id']
        if sample not in manifest or rater not in RATERS or rater in grouped[sample]:
            raise ValueError(f'Unexpected or duplicate sample/rater pair: {sample}/{rater}')
        for field in SCORES:
            value = Decimal(row[field])
            if not value.is_finite() or value != value.to_integral_value() or not 1 <= value <= 5:
                raise ValueError(f'Invalid rating: {sample}/{rater}/{field}')
        grouped[sample][rater] = row
    if set(grouped) != set(manifest):
        raise ValueError('Individual ratings do not cover all audio IDs')

    expected_audio = set()
    audio_names = {f'{i}_humanlike100.wav' for i in range(1, 101)}
    header_notes = []
    for sample, row in manifest.items():
        raters = grouped[sample]
        if set(raters) != RATERS or int(means[sample]['rater_count']) != 10:
            raise ValueError(f'Incomplete rater coverage: {sample}')
        parts = {PARTITIONS[r['partition']] for r in raters.values()}
        if parts != {row['partition']} or means[sample]['partition'] != row['partition']:
            raise ValueError(f'Partition mismatch: {sample}')
        for field in SCORES:
            average = sum(Decimal(r[field]) for r in raters.values()) / 10
            if average != Decimal(means[sample][field]):
                raise ValueError(f'Mean mismatch: {sample}/{field}')
        path = (root / row['file']).resolve()
        if (path.parent != (root / 'audio').resolve()
                or row['file'] != f'audio/{path.name}'
                or path.stem != sample
                or path.name not in audio_names or path in expected_audio):
            raise ValueError(f'Unexpected audio path: {sample}')
        expected_audio.add(path)
        if path.stat().st_size != int(row['bytes']):
            raise ValueError(f'Audio size mismatch: {sample}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Audio SHA-256 mismatch: {sample}')
        duration, rate, channels, oversized = wav_metadata(path)
        if (abs(duration - float(row['duration_s'])) > 1e-8
                or rate != int(row['sample_rate']) or channels != int(row['channels'])):
            raise ValueError(f'Audio metadata mismatch: {sample}')
        if oversized:
            header_notes.append(path.name)
    if expected_audio != {p.resolve() for p in (root / 'audio').glob('*.wav')}:
        raise ValueError('Unexpected or missing waveform files')
    if Counter(r['partition'] for r in manifest.values()) != {'human': 50, 'machine': 50}:
        raise ValueError('Expected the original 50 human / 50 machine partition')
    print('PASS: 100 audio files; 10 anonymous raters; 1,000 rating rows; 9,000 scores.')
    print('All audio hashes, sample IDs, partitions, and 900 mean values match.')
    if header_notes:
        print('Original oversized WAV data header retained; duration uses available samples:',
              ', '.join(header_notes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    validate(parser.parse_args().root)
