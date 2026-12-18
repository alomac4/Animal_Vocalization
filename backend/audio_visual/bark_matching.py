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
DEFAULT_ACOUSTIC_DEPTH = dict(enabled=False,minimum_anchors=2,minimum_depth_frames=2,
                              minimum_consistency=.5,maximum_depth_dispersion=.35,
                              minimum_signal_to_noise=2.)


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


def acoustic_depth_options(overrides=None):
    data = dict(DEFAULT_ACOUSTIC_DEPTH)
    if overrides is not None:
        if not isinstance(overrides,dict) or set(overrides)-set(data):
            raise ValueError('Unknown acoustic/depth option')
        data.update(overrides)
    if type(data['enabled']) is not bool:
        raise ValueError('Acoustic/depth enabled must be boolean')
    for name in ('minimum_anchors','minimum_depth_frames'):
        value=data[name]
        if type(value) is not int or not 2<=value<=128:
            raise ValueError('Invalid acoustic/depth evidence count')
    for name in ('minimum_consistency','maximum_depth_dispersion','minimum_signal_to_noise'):
        value=data[name]
        if type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError('Nonfinite acoustic/depth gate')
    if (not 0<data['minimum_consistency']<=1 or not 0<data['maximum_depth_dispersion']<=1
            or not 1<=data['minimum_signal_to_noise']<=100):
        raise ValueError('Invalid acoustic/depth gate')
    return data


def unit(vector):
    x=np.asarray(vector,dtype=np.float64)
    if x.ndim!=1 or not 1<=len(x)<=4096 or not np.isfinite(x).all() or np.linalg.norm(x)<=0:
        raise ValueError('Invalid exploratory acoustic feature')
    return x/np.linalg.norm(x)


def empty(reason):
    return dict(suggested_dog_id=None,method=None,reason=reason,
                mouth_synchrony=None,signature_similarity=None,breed_compatibility=None,
                visual_depth_metres=None,acoustic_distance_metres=None,distance_consistency=None)


def match_events(events, table, overrides=None, acoustic_depth=None):
    """Input features are private; output contains bounded reviewable hints only."""
    g=gates(overrides);depth_options=acoustic_depth_options(acoustic_depth)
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
            # Every prior independent anchor must agree. A chain of pairwise-near
            # barks cannot gradually drift a provisional dog signature.
            if min(similarities)<g['signature_similarity']:
                results[index]=empty('mouth_signature_conflict');continue
        results[index]=dict(empty('uncalibrated_mouth_hypothesis'),suggested_dog_id=dog,
                            method='mouth_motion',mouth_synchrony=round(mouth['score'],6))
        # Context supports must also be disjoint; repeated overlapping views do
        # not become multiple independent acoustic anchors.
        bank=anchors.setdefault(dog,[])
        if all(a['content_sha256']!=event['content_sha256'] and
               (event['context_start_original_sample']>=a['context_end_original_sample'] or event['context_end_original_sample']<=a['context_start_original_sample']) for a in bank):
            bank.append(dict(vector=vector,content_sha256=event['content_sha256'],
                             context_start_original_sample=event['context_start_original_sample'],context_end_original_sample=event['context_end_original_sample'],
                             acoustic_level=event.get('acoustic_level'),depth=candidate.get('depth')))
    profiles={dog:unit(np.mean([a['vector'] for a in bank],axis=0)) for dog,bank in anchors.items()
              if len(bank)>=g['minimum_anchors']}
    distance_profiles={}
    if depth_options['enabled']:
        for dog,bank in anchors.items():
            values=[]
            for anchor in bank:
                level=anchor.get('acoustic_level');depth=anchor.get('depth')
                if (type(level) in (int,float) and math.isfinite(level) and level>0
                        and isinstance(depth,dict) and type(depth.get('metres')) in (int,float)
                        and math.isfinite(depth['metres']) and depth['metres']>0
                        and type(depth.get('frame_count')) is int
                        and depth['frame_count']>=depth_options['minimum_depth_frames']):
                    values.append(level*depth['metres'])
            if len(values)>=depth_options['minimum_anchors']:
                # RMS pressure approximately falls as 1/r in a free field. This
                # same-video median is only a relative source-level proxy; camera
                # AGC, reflections and bark effort remain uncontrolled.
                distance_profiles[dog]=float(np.median(values))
    # Pass 2 uses a frozen bank and only actual visible tracks. No matches feed
    # the bank and an unrelated/same-breed/single visible dog is never sufficient.
    for index,event in enumerate(events):
        if results[index]['method'] is not None:
            continue
        if not event['candidates']:
            results[index]=empty('no_visible_candidate');continue
        vector=unit(event['embedding']); ranked=[];depth_missing=False;depth_conflict=False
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
            distance=None
            if depth_options['enabled']:
                level=event.get('acoustic_level');depth=candidate.get('depth');proxy=distance_profiles.get(dog)
                if (type(level) not in (int,float) or not math.isfinite(level) or level<=0 or proxy is None
                        or not isinstance(depth,dict) or type(depth.get('metres')) not in (int,float)
                        or not math.isfinite(depth['metres']) or depth['metres']<=0
                        or type(depth.get('frame_count')) is not int
                        or depth['frame_count']<depth_options['minimum_depth_frames']):
                    depth_missing=True;continue
                acoustic_metres=proxy/level;visual_metres=depth['metres']
                if not .1<=acoustic_metres<=200:
                    depth_conflict=True;continue
                consistency=math.exp(-abs(math.log(acoustic_metres/visual_metres)))
                distance=(visual_metres,acoustic_metres,consistency)
                if consistency<depth_options['minimum_consistency']:
                    depth_conflict=True;continue
            ranked.append((dog,signature,score,distance))
        if len(ranked)==1:
            dog,signature,compatibility,distance=ranked[0]
            results[index]=dict(empty('uncalibrated_frozen_signature_hypothesis'),suggested_dog_id=dog,
                method='signature_visual_breed',signature_similarity=round(signature,6),
                breed_compatibility=round(compatibility,6))
            if distance is not None:
                visual_metres,acoustic_metres,consistency=distance
                results[index].update(visual_depth_metres=round(visual_metres,3),
                    acoustic_distance_metres=round(acoustic_metres,3),distance_consistency=round(consistency,6))
        elif len(ranked)>1:
            results[index]=empty('signature_ambiguous')
        elif results[index]['reason']=='insufficient_evidence':
            if depth_conflict:results[index]=empty('acoustic_visual_distance_conflict')
            elif depth_missing:results[index]=empty('acoustic_visual_distance_unavailable')
            elif event.get('mouth_processing_failed'):results[index]=empty('mouth_processing_unavailable')
            elif not any(candidate['mouth']['available'] for candidate in event['candidates'].values()):
                results[index]=empty('mouth_evidence_unavailable')
            else:results[index]=empty('no_supported_signature_and_breed_match')
    return results
