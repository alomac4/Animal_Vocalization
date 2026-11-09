"""Offline general-animal -> dog -> bark pilot using one pretrained score vector.

No new model or trained specialist is implied. Parent/child logits need not agree;
explicit dog-call evidence keeps the dog branch eligible despite a low parent.
All categories remain nonexclusive and all scores remain uncalibrated.
"""
from .categories import aggregate
from .contracts import validate_score


GENERAL_MIDS = {
    'animal_parent': ['/m/0jbk'],
    'domestic_parent': ['/m/068hy'],
    'dog': ['/m/0bt9lr', '/m/05tny_', '/m/07r_k2n', '/m/07qf0zm',
            '/m/07rc7d9', '/m/0ghcn6', '/t/dd00136'],
    'cat': ['/m/01yrx', '/m/02yds9', '/m/07qrkrw', '/m/07rjwbb', '/m/07r81j2'],
    'bird': ['/m/015p6', '/m/020bb7', '/m/07pggtn', '/m/07sx8x_',
             '/m/09b5t', '/m/07qn5dc'],
}
DOG_CALL_MIDS = {
    'bark': ['/m/05tny_', '/m/07rc7d9'],
    'yip': ['/m/07r_k2n'],
    'howl': ['/m/07qf0zm'],
    'growl': ['/m/0ghcn6'],
    'whimper': ['/t/dd00136'],
}


def dog_bark_hierarchy(scores, classes, *, route_threshold=.2, bark_threshold=.3):
    """Return diagnostic route/call evidence, never an animal identity or label.

    The hierarchy groups AudioSet MIDs; it is not two independent models. A future
    trained specialist replaces the refinement stage and needs separate validation.
    Other species are retained as evidence, not assigned a dog bark. Unknown broad
    animals do not become "other mammals" by exclusion.
    """
    for threshold in (route_threshold, bark_threshold):
        validate_score(threshold)
        if threshold == 0:
            raise ValueError('Pilot thresholds must be positive')
    general, _ = aggregate(scores, classes, GENERAL_MIDS, top_k=1)
    calls, _ = aggregate(scores, classes, DOG_CALL_MIDS, top_k=1)
    dog_parent, _ = aggregate(scores, classes, {'dog_parent': ['/m/0bt9lr']}, top_k=1)
    dog_eligible = general['dog'] >= route_threshold
    bark_candidate = dog_eligible and calls['bark'] >= bark_threshold
    return {'schema_version': '1.0', 'stage': 'offline_general_to_dog_bark_pilot',
            'general_evidence': general,
            'animal_evidence_max': max(general.values()),
            'candidate_species': [name for name in ('dog', 'cat', 'bird') if general[name] >= route_threshold],
            'dog_parent_score': dog_parent['dog_parent'],
            'dog_branch_eligible': dog_eligible,
            'dog_route_reason': ('parent_or_explicit_dog_call' if dog_eligible else 'insufficient_dog_evidence'),
            'dog_call_evidence': calls,
            'bark_candidate': bark_candidate,
            'call_status': ('candidate_bark' if bark_candidate else
                            'dog_evidence_bark_unconfirmed' if dog_eligible else 'dog_branch_not_selected'),
            'calibration_status': 'uncalibrated',
            'model_usage': 'shared_pretrained_multilabel_scores_no_trained_specialist',
            'policy': {'route_threshold': route_threshold, 'bark_threshold': bark_threshold,
                       'bark_mids': DOG_CALL_MIDS['bark']},
            'source_visibility': 'unknown', 'assigned_profile_id': None,
            'automatic_enrollment_enabled': False}
