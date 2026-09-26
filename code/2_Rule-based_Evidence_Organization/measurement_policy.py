"""Exclude unvalidated whole-utterance perturbation evidence from judge inputs.

Stage-1 observations remain untouched for reproducibility. This is a versioned
evidence policy, not a new threshold fitted to human ratings.
"""
import copy

POLICY = 'exclude_unvalidated_perturbation_v1'

def apply_measurement_policy(evidence):
    result=copy.deepcopy(evidence)
    tags=result.get('global_tags',{})
    for key in ('jitter_tag','shimmer_tag','acoustic_realism_tag'):
        tags.pop(key,None)
    praat=result.get('tool_observations',{}).get('acoustic_features',{}).get('praat',{})
    for key in ('jitter','shimmer'):
        praat.pop(key,None)
    # Unexpected copies should stop export rather than silently leak evidence.
    def check(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if 'jitter' in k.lower() or 'shimmer' in k.lower():raise ValueError('Unexpected perturbation field: '+k)
                check(v)
        elif isinstance(value,list):
            for v in value:check(v)
        elif isinstance(value,str) and any(k in value.lower() for k in ('jitter','shimmer')):
            raise ValueError('Unexpected perturbation prose in judge evidence')
    # Spoken words may legitimately contain 'jitter' or 'shimmer'; never edit
    # transcript/token content to satisfy a measurement-field policy.
    check(result.get('global_tags',{}))
    check(result.get('tool_observations',{}))
    return result
