"""Category aggregation by actual AudioSet machine IDs, never guessed indices."""
import csv
from pathlib import Path

from .contracts import integer, validate_score


def class_map(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or [int(r['index']) for r in rows] != list(range(len(rows))):
        raise ValueError('Class map must have contiguous output indices')
    mids = [r['mid'] for r in rows]
    if len(set(mids)) != len(rows) or any(not r['display_name'] or not r['mid'] for r in rows):
        raise ValueError('Class map IDs must be unique and named')
    return rows


def aggregate(scores, classes, category_mids, top_k=5):
    integer(top_k, 'top k', 1)
    if len(scores) != len(classes):
        raise ValueError('Model output and class map dimensions differ')
    for score in scores:
        validate_score(score)
    indices = {row['mid']: i for i, row in enumerate(classes)}
    categories = {}
    for name, mids in category_mids.items():
        if not name or not mids or any(mid not in indices for mid in mids):
            raise ValueError('Category map refers to unavailable class IDs')
        # Max avoids treating correlated parent/child classes as independent.
        categories[name] = max(scores[indices[mid]] for mid in mids)
    top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top_k]
    return categories, [{**classes[i], 'score': scores[i]} for i in top]
