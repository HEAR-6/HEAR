"""Completion is determined by valid outputs, never the number of attempts."""
from collections import defaultdict

def trial_counts(records):
    counts=defaultdict(lambda: {'attempts':0,'valid':0,'truncated':False})
    for r in records:
        key=(r.get('condition','hear'),r['sample'])
        c=counts[key];c['attempts']=max(c['attempts'],int(r.get('attempt',r.get('run',0)) or 0))
        c['valid']+=bool(r.get('valid',False))
        c['truncated']|=r.get('finish_reason')=='length'
    return counts

def next_trials(records,units,target=3):
    if target<1:raise ValueError('target must be positive')
    counts=trial_counts(records)
    pending=[]
    for condition,sample in units:
        c=counts[(condition,sample)]
        if c['valid']<target:
            pending.append({'condition':condition,'sample':sample,'attempt':c['attempts']+1,'valid_index':c['valid']+1,'had_truncation':c['truncated']})
    return pending
