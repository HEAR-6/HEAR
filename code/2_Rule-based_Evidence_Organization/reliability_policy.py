"""Reliability-aware Step-2 evidence policy.

Adds provenance and conflict summaries without fitting thresholds to human labels.
It never changes raw observations or word/segment measurements.
"""
import copy, math
POLICY='reliability_conflict_v1'
def _finite(x): return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def _valid_count(x):
 if isinstance(x,dict): return sum(_valid_count(v) for v in x.values())
 if isinstance(x,list): return sum(_valid_count(v) for v in x)
 return int(_finite(x))
def apply_reliability_policy(evidence):
 r=copy.deepcopy(evidence);g=r.setdefault('global_tags',{});obs=r.get('tool_observations',{}) or {}
 status=r.setdefault('evidence_status',{});status['policy']=POLICY;status['labels_loaded']=False
 status['measurement_rule']='missing, nonfinite, failed, or unsupported measurements are unavailable; no negative inference'
 status['source_counts']={'global_tags':_valid_count(g),'tool_observations':_valid_count(obs),'word_level':len(r.get('word_level',[]) or []),'segment_level':len(r.get('segment_level',[]) or [])}
 status['reliability_levels']={'high':'time-aligned and internally valid','medium':'valid aggregate without independent corroboration','low':'single estimator or unsupported qualitative interpretation','unavailable':'missing/failed/nonfinite'}
 # Use only structural corroboration; no quality thresholds.
 conflicts=[]
 acoustic=obs.get('acoustic_features',{}) if isinstance(obs,dict) else {}
 if isinstance(acoustic,dict):
  praat=acoustic.get('praat',{}) or {};lib=acoustic.get('librosa',{}) or {}
  if _finite(praat.get('hnr_db')) and not _finite(lib.get('rt60_seconds')): conflicts.append({'topic':'acoustic_environment','reason':'only_one_estimator_available','confidence':'low'})
  if g.get('speaker_stability_tag') in {'not_assessable',None}: conflicts.append({'topic':'speaker_consistency','reason':'speaker_measurement_unavailable','confidence':'unavailable'})
 if not r.get('word_level'): conflicts.append({'topic':'word_alignment','reason':'word_evidence_unavailable','confidence':'unavailable'})
 if not r.get('segment_level'): conflicts.append({'topic':'segment_structure','reason':'segment_evidence_unavailable','confidence':'unavailable'})
 status['conflicts']=conflicts;status['use_for_rating']='Use valid local evidence first; downgrade unsupported or conflicting summaries.'
 return r
