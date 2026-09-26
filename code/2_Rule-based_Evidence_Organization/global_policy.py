"""Descriptive global evidence v2. No human labels or fitted thresholds.

Only replaces global_tags; word/segment/tool evidence is preserved verbatim.
Missing measurements stay null. These summaries do not imply quality scores.
"""
import copy
import math

def number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

def summary(values):
    values = [v for x in values if (v := number(x)) is not None]
    return {'n': len(values), 'mean': sum(values)/len(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None}

def apply_global_policy(evidence, raw):
    result = copy.deepcopy(evidence)
    duration = number(raw.get('duration'))
    duration = duration if duration is not None and duration > 0 else None
    alignment = raw.get('alignment') or {}
    words = alignment.get('words')
    words_available = isinstance(words, list) and len(words) > 0
    words = [w for w in (words or []) if isinstance(w, dict)]
    valid_timing = [w for w in words if number(w.get('start')) is not None and number(w.get('end')) is not None and 0 <= w['start'] <= w['end'] and (duration is None or w['end'] <= duration)]
    last = max(valid_timing, key=lambda w: w['end']) if valid_timing else None
    def prosody(w, key): return number((w.get('prosody') or {}).get(key))
    breath = raw.get('breath_detection') or {}
    intervals = breath.get('intervals')
    spans = []
    rejected = 0
    if isinstance(intervals, list):
        for item in intervals:
            a, b = (number(item.get('start')), number(item.get('end'))) if isinstance(item, dict) else (None, None)
            if duration is None or a is None or b is None or a < 0 or b < a or b > duration:
                rejected += 1
            else: spans.append((a,b))
    merged = []
    for a,b in sorted(spans):
        if merged and a <= merged[-1][1]: merged[-1][1] = max(b,merged[-1][1])
        else: merged.append([a,b])
    coverage = sum(b-a for a,b in merged) if isinstance(intervals,list) and duration and not rejected else None
    acoustic = raw.get('acoustic_features') or {}
    praat = acoustic.get('praat') or {}; librosa = acoustic.get('librosa') or {}
    f0 = praat.get('fundamental_frequency') or {}
    ecapa = raw.get('speaker_stability_ecapa') or {}
    similarities = ecapa.get('adjacent_similarities')
    mfcc = (librosa.get('mfcc') or {}).get('coefficients') or []
    result['global_tags'] = {
        'policy': 'descriptive_global_v2',
        'interpretation': 'Observed summaries only; no calibrated naturalness or human-likeness thresholds. Null means unavailable, not normal or abnormal.',
        'duration_seconds': duration,
        'aligned_token_count': len(words) if words_available else None,
        'aligned_tokens_per_second': len(words)/duration if words_available and duration else None,
        'rate_unit': 'Alignment tokens per total audio second; language/tokenization dependent; not an articulation-rate judgement.',
        'word_stress': summary(prosody(w,'stress') for w in words),
        'word_boundary': summary(prosody(w,'boundary_score') for w in words),
        'last_aligned_word_boundary_score': prosody(last,'boundary_score') if last else None,
        'detected_breath_intervals': {'count':len(intervals) if isinstance(intervals,list) else None, 'invalid_interval_count':rejected, 'union_seconds':coverage, 'audio_fraction':coverage/duration if coverage is not None else None, 'meaning':'Breath-detector output; not a silence or pause estimate. Empty detection is not evidence of absent breathing.'},
        'hnr_db': number(praat.get('hnr_db')),
        'rt60_seconds_estimate': number(librosa.get('rt60_seconds')),
        'f0_mean_hz': number(f0.get('mean_hz')),
        'f0_std_hz': number(f0.get('std_hz')),
        'mfcc_coefficient_std_summary': summary(x.get('std') for x in mfcc if isinstance(x,dict)),
        'adjacent_speaker_embedding_cosine': summary(similarities if isinstance(similarities,list) else []),
        'scope': 'Whole-utterance aggregates lack local timing and estimator reliability metadata; speaker cosine does not by itself establish identity drift.'
    }
    return result
