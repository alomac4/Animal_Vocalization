"""Closed-set visual retrieval diagnostics over explicitly labeled crop examples.

This does not enroll pets, score unseen identities, or establish tracking quality.
Gallery/query crops must be content-distinct; preprocessing and model versions
must agree. Scores and similarities are not calibrated identity probabilities.
"""
import math


def rank_retrieval(gallery, queries, score):
    """Compute rank-1 and mAP; reject missing labels or exact content leakage.

    Items contain item_id, identity_id, content_sha256 and caller-owned features.
    score(query, gallery_item) supplies similarity, with higher ranked first.
    Unknown queries without a gallery anchor are explicitly excluded from this
    closed-set metric rather than forced into an existing individual.
    """
    if not gallery or not queries or len(gallery) > 1000 or len(queries) > 1000:
        raise ValueError('Expected bounded nonempty retrieval sets')
    ids, hashes = set(), set()
    for row in [*gallery, *queries]:
        if (not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                for k in ('item_id', 'identity_id', 'content_sha256')) or row['item_id'] in ids):
            raise ValueError('Retrieval examples require unique IDs, content hashes and explicit identity labels')
        ids.add(row['item_id'])
    gallery_hashes = {row['content_sha256'] for row in gallery}
    if gallery_hashes & {row['content_sha256'] for row in queries}:
        raise ValueError('Exact gallery/query content leakage')
    known_ids = {row['identity_id'] for row in gallery}
    results, unknown = [], []
    for query in queries:
        if query['identity_id'] not in known_ids:
            unknown.append(query['item_id'])
            continue
        scored = [(score(query, reference), reference) for reference in gallery]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value, _ in scored):
            raise ValueError('Nonfinite retrieval similarity')
        ranked = sorted(scored, key=lambda pair: (-pair[0], pair[1]['item_id']))
        relevant = sum(row['identity_id'] == query['identity_id'] for row in gallery)
        seen, precision_sum = 0, 0.0
        for rank, (_, reference) in enumerate(ranked, start=1):
            if reference['identity_id'] == query['identity_id']:
                seen += 1
                precision_sum += seen / rank
        results.append({'query_id': query['item_id'], 'reference_identity_id': query['identity_id'],
                        'top_identity_id': ranked[0][1]['identity_id'],
                        'top_item_id': ranked[0][1]['item_id'],
                        'top_similarity': ranked[0][0],
                        'rank_1_correct': ranked[0][1]['identity_id'] == query['identity_id'],
                        'average_precision': precision_sum / relevant})
    count = len(results)
    return {'schema_version': '1.0', 'gallery_examples': len(gallery), 'query_examples': len(queries),
            'scored_known_queries': count, 'excluded_unknown_query_ids': unknown,
            'rank_1': sum(row['rank_1_correct'] for row in results) / count if count else None,
            'mean_average_precision': sum(row['average_precision'] for row in results) / count if count else None,
            'queries': results,
            'scope': 'closed_set_crop_retrieval_not_tracking_or_open_set_identity',
            'score_semantics': 'similarity_not_identity_probability'}
