"""Experimental two-pass within-video bark hypotheses, never source assignments.

Only mouth-motion hypotheses seed a provisional bank. The frozen second pass
cannot learn from its own signature matches. All numeric gates are untuned demo
heuristics, not calibrated identity thresholds; unknown remains a live hypothesis.
"""
import math
import numpy as np
from .breed_compatibility import breed_compatibility

METHODS = ('mouth_motion', 'signature_visual_breed')
DEFAULT_GATES = dict(mouth_score=.65,mouth_control_margin=.15,mouth_candidate_margin=.10,
                     mouth_coverage=.5,minimum_mouth_pairs=6,signature_similarity=.98,
                     signature_margin=.02,minimum_anchors=2,breed_compatibility=.5,
                     breed_coverage=.2,minimum_visible_frames=3)


def gates(overrides=None):
    data = dict(DEFAULT_GATES)
    if overrides is not None:
        if not isinstance(overrides,dict) or set(overrides)-set(data):
            raise ValueError('Unknown matching gates')
        data.update(overrides)
    for name,value in data.items():
        if type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError('Nonfinite matching gate')
        if name.startswith('minimum_'):
            if type(value) is not int or not 1<=value<=128:
                raise ValueError('Invalid minimum evidence count')
        elif not 0<value<=1:
            raise ValueError('Invalid uncalibrated demo gate')
    if data['minimum_anchors']<2 or data['minimum_mouth_pairs']<6:
        raise ValueError('Insufficient independent evidence requirement')
    return data


def unit(vector):
    x=np.asarray(vector,dtype=np.float64)
    if x.ndim!=1 or not 1<=len(x)<=4096 or not np.isfinite(x).all() or np.linalg.norm(x)<=0:
        raise ValueError('Invalid exploratory acoustic feature')
    return x/np.linalg.norm(x)


def empty(reason):
    return dict(suggested_dog_id=None,method=None,reason=reason,
                mouth_synchrony=None,signature_similarity=None,breed_compatibility=None)


def match_events(events, table, overrides=None):
    """Input features are private; output contains bounded reviewable hints only."""
    g=gates(overrides)
    if not isinstance(events,list) or len(events)>128:
        raise ValueError('Too many matching events')
    results=[empty('insufficient_evidence') for _ in events]
    anchors={}
    previous_end=-1
    for event in events:
        if (not math.isfinite(event['start_seconds']) or not math.isfinite(event['end_seconds'])
                or event['start_seconds']<previous_end or event['end_seconds']<=event['start_seconds']
                or len(event['candidates'])>64):
            raise ValueError('Invalid/nonindependent event interval')
        previous_end=event['end_seconds']
        unit(event['embedding'])
    # Pass 1: fixed-zero-lag mouth hypotheses, never calibrated confirmations.
    for index,event in enumerate(events):
        candidates=event['candidates']
        ranked=sorted(((dog,c) for dog,c in candidates.items() if c['mouth']['available']),
                      key=lambda pair:pair[1]['mouth']['score'],reverse=True)
        if not ranked:
            continue
        dog,candidate=ranked[0];mouth=candidate['mouth']
        if (mouth['score']<g['mouth_score'] or mouth['score']-mouth['control']<g['mouth_control_margin']
                or mouth['coverage']<g['mouth_coverage'] or mouth['pair_count']<g['minimum_mouth_pairs']
                or (len(ranked)>1 and mouth['score']-ranked[1][1]['mouth']['score']<g['mouth_candidate_margin'])):
            results[index]=empty('mouth_ambiguous_or_unsynchronized')
            continue
        vector=unit(event['embedding'])
        # A previously anchored acoustic conflict blocks another mouth hint.
        if dog in anchors:
            similarities=[float(vector@a['vector']) for a in anchors[dog]]
            if max(similarities)<g['signature_similarity']:
                results[index]=empty('mouth_signature_conflict');continue
        results[index]=dict(empty('uncalibrated_mouth_hypothesis'),suggested_dog_id=dog,
                            method='mouth_motion',mouth_synchrony=round(mouth['score'],6))
        # Context supports must also be disjoint; repeated overlapping views do
        # not become multiple independent acoustic anchors.
        bank=anchors.setdefault(dog,[])
        if all(a['content_sha256']!=event['content_sha256'] and
               (event['context_start_original_sample']>=a['context_end_original_sample'] or event['context_end_original_sample']<=a['context_start_original_sample']) for a in bank):
            bank.append(dict(vector=vector,content_sha256=event['content_sha256'],
                             context_start_original_sample=event['context_start_original_sample'],context_end_original_sample=event['context_end_original_sample']))
    profiles={dog:unit(np.mean([a['vector'] for a in bank],axis=0)) for dog,bank in anchors.items()
              if len(bank)>=g['minimum_anchors']}
    # Pass 2 uses a frozen bank and only actual visible tracks. No matches feed
    # the bank and an unrelated/same-breed/single visible dog is never sufficient.
    for index,event in enumerate(events):
        if results[index]['method'] is not None:
            continue
        if not event['candidates']:
            results[index]=empty('no_visible_candidate');continue
        vector=unit(event['embedding']); ranked=[]
        all_scores={dog:float(vector@prototype) for dog,prototype in profiles.items()}
        for dog,candidate in event['candidates'].items():
            if (dog not in profiles or candidate['mouth']['available']
                    or candidate['visible_frames']<g['minimum_visible_frames']):
                continue
            compatibility=breed_compatibility(event['breed_weights'],
                {candidate['breed']:1.0} if candidate['breed'] else {},table)
            score=compatibility['compatibility_given_supported_pairs']
            if (score is None or compatibility['supported_pair_mass']<g['breed_coverage']
                    or score<g['breed_compatibility']):
                continue
            signature=all_scores[dog]
            competitors=[value for other,value in all_scores.items() if other!=dog]
            if (signature<g['signature_similarity'] or
                    (competitors and signature-max(competitors)<g['signature_margin'])):
                continue
            ranked.append((dog,signature,score))
        if len(ranked)==1:
            dog,signature,compatibility=ranked[0]
            results[index]=dict(empty('uncalibrated_frozen_signature_hypothesis'),suggested_dog_id=dog,
                method='signature_visual_breed',signature_similarity=round(signature,6),
                breed_compatibility=round(compatibility,6))
        elif len(ranked)>1:
            results[index]=empty('signature_ambiguous')
        elif results[index]['reason']=='insufficient_evidence':
            results[index]=empty('no_supported_signature_and_breed_match')
    return results
