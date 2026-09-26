"""Strict future output contract and explicit legacy-only brace compatibility."""
import json,re

NATURALNESS_DIMS=('Pronunciation & Articulation','Prosody & Expression','Rhythm & Continuity','Voice Quality & Stability','Audible Artifacts')

def unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('duplicate JSON key: '+key)
        result[key]=value
    return result

def validate(data,dimensions=NATURALNESS_DIMS,overall='overall_naturalness'):
    if not isinstance(data,dict) or set(data)!={'evaluations',overall}:raise ValueError('top-level schema mismatch')
    entries=data['evaluations']
    if not isinstance(entries,list) or len(entries)!=len(dimensions):raise ValueError('wrong dimension count')
    if not all(isinstance(x,dict) for x in entries):raise ValueError('invalid dimension object')
    if {x.get('dimension') for x in entries}!=set(dimensions):raise ValueError('dimension mismatch')
    for i,x in enumerate(entries+[data[overall]]):
        expected={'dimension','rating','reason'} if i<len(entries) else {'rating','reason'}
        if not isinstance(x,dict) or set(x)!=expected:raise ValueError('rating schema mismatch')
        if type(x['rating']) is not int or not 1<=x['rating']<=5:raise ValueError('invalid rating')
        if not isinstance(x['reason'],str) or not x['reason'].strip():raise ValueError('empty reason')
    return data

def parse(text,finish_reason='stop',legacy_brace_repair=False,dimensions=NATURALNESS_DIMS,overall='overall_naturalness'):
    if finish_reason!='stop':raise ValueError('truncated or failed generation')
    if '<think>' in text and '</think>' not in text:raise ValueError('unterminated reasoning')
    answer=text.rsplit('</think>',1)[-1].strip()
    # Wrapping fences may be removed, but no prose or first-object extraction.
    if answer.startswith('```json\n') and answer.endswith('\n```'):answer=answer[8:-4].strip()
    elif answer.startswith('```\n') and answer.endswith('\n```'):answer=answer[4:-4].strip()
    repaired=False
    try:d=json.loads(answer,object_pairs_hook=unique_object)
    except json.JSONDecodeError:
        if not legacy_brace_repair:raise
        fixed,n=re.subn(r'("reason"\s*:\s*"(?:\\.|[^"\\])*")\s*(\]\s*,\s*"overall_naturalness")',r'\1}\2',answer)
        if n!=1:raise
        d=json.loads(fixed,object_pairs_hook=unique_object);repaired=True
    return validate(d,dimensions,overall),{'legacy_single_brace_repair':repaired}
