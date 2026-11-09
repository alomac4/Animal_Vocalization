"""Exploratory CPU temporal head over frozen native PANNs scores.

Training uses strong fractional event occupancy of original-sample bins, not
pseudo-labels. Source-group partitioning, normalization and BCE weights are
training-only. This preserves the native 320 ms grid and assigns no identities.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .categories import class_map
from .contracts import AudioClock, seconds
from .evaluation import evaluate_events, validate_manifest
from .events import propose
from .refinement import _model_fingerprint, _validate_native_windows, canonical_hash, validate_disjoint


HEAD_VERSION = 'native_score_temporal_conv_v1'
CATEGORIES = ('dog', 'cat')
THRESHOLDS = (.3, .5, .7)
CLASS_ROWS = [{'index': str(i), 'mid': 'event_head/'+category, 'display_name': category}
              for i, category in enumerate(CATEGORIES)]
CATEGORY_MIDS = {category: ['event_head/'+category] for category in CATEGORIES}
MAX_RUN_BYTES = 16 * 1024 * 1024


def make_model():
    import torch
    class TemporalHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(527, 16, kernel_size=5, padding=2)
            self.output = torch.nn.Conv1d(16, 2, kernel_size=1)

        def forward(self, inputs):
            return self.output(torch.relu(self.conv(inputs)))
    return TemporalHead()


def split_references(references, audit):
    validate_disjoint(references, audit)
    lookup = validate_manifest(references)
    # Connected source components prevent crops/recordings sharing any source
    # group from crossing the newly defined train/validation boundary.
    parents = {rid: rid for rid in lookup}
    def find(rid):
        while parents[rid] != rid:
            parents[rid] = parents[parents[rid]]
            rid = parents[rid]
        return rid
    group_owner = {}
    for rid, rec in lookup.items():
        for group in rec['source_group_ids']:
            if group in group_owner:
                parents[find(rid)] = find(group_owner[group])
            else:
                group_owner[group] = rid
    components = {}
    for rid in lookup:
        components.setdefault(find(rid), []).append(rid)
    strata = {'dog_positive': [], 'cat_only': [], 'negative': []}
    for ids in components.values():
        present = {event['category'] for rid in ids for event in lookup[rid]['events']}
        kind = 'dog_positive' if 'dog' in present else 'cat_only' if 'cat' in present else 'negative'
        key = canonical_hash(sorted(group for rid in ids for group in lookup[rid]['source_group_ids']))
        strata[kind].append((key, ids))
    assignments = {}
    for kind, groups in strata.items():
        if len(groups) < 2:
            raise ValueError('Each predefined stratum needs independent train and validation sources')
        groups.sort()
        validation_count = max(1, round(len(groups)/3))
        for index, (_, ids) in enumerate(groups):
            for rid in ids:
                assignments[rid] = 'validation' if index < validation_count else 'train'
    records = [{**rec, 'split': assignments[rid]} for rid, rec in lookup.items()]
    result = {**references, 'recordings': records,
              'split_id': 'exploratory-native-head-source-stratified-seed0-v1',
              'prior_use': 'All input recordings previously used for postprocessor validation; not blinded generalization.'}
    validate_manifest(result)
    if audit is not None:
        test_groups = {g for rec in validate_manifest(audit).values() for g in rec['source_group_ids']}
        if any(test_groups.intersection(rec['source_group_ids']) for rec in records):
            raise ValueError('Training/validation source overlaps the untouched test audit')
    return result


def load_runs(references, root, classes_path, config, *, allow_unlabeled=False):
    if allow_unlabeled:
        # Caller supplies metadata facts only. Labels are neither needed nor read.
        lookup = {rec['recording_id']: rec for rec in references['recordings']}
        if len(lookup) != len(references['recordings']):
            raise ValueError('Duplicate inference recording IDs')
        for rec in lookup.values():
            AudioClock(rec['sample_rate'], rec['sample_frames'], rec['channels'])
    else:
        lookup = validate_manifest(references)
    classes = class_map(classes_path)
    if len(classes) != 527:
        raise ValueError('The temporal head requires the actual 527-output PANNs class map')
    data, provenance = {}, []
    for rid, rec in lookup.items():
        directory = Path(root)/rid
        paths = [directory/'recording.json', directory/'model_windows.json']
        if any(not p.is_file() or p.stat().st_size > MAX_RUN_BYTES for p in paths):
            raise ValueError('Missing or oversized completed inference run')
        raw_metadata, raw_windows = [p.read_bytes() for p in paths]
        metadata, windows = json.loads(raw_metadata), json.loads(raw_windows)
        if (type(metadata.get('error_count')) is not int or metadata['error_count'] != 0
                or metadata.get('recording_id') != rid or metadata.get('source_sha256') != rec.get('source_sha256')
                or _model_fingerprint(metadata.get('config')) != _model_fingerprint(config)):
            raise ValueError('Run completion/source/model provenance mismatch')
        pcm = metadata.get('pcm', {})
        if (pcm.get('original_sample_rate') != rec['sample_rate']
                or pcm.get('original_sample_frames') != rec['sample_frames']
                or pcm.get('original_channels') != rec.get('channels', 1)):
            raise ValueError('Run and reference original sample clocks differ')
        if not allow_unlabeled and any(rec['category_coverage'].get(category) != 'complete' for category in CATEGORIES):
            raise ValueError('Strong exhaustive dog/cat annotations are required')
        _validate_native_windows(rec, windows)
        values = np.asarray([window['scores'] for window in windows], dtype=np.float32)
        if values.shape != (len(windows), 527) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError('Expected finite 527-dimensional native score features')
        clipped = np.clip(values, 1e-5, 1-1e-5)
        data[rid] = {'windows': windows, 'features': np.log(clipped/(1-clipped))}
        provenance.append({'recording_id': rid, 'source_sha256': rec['source_sha256'],
                           'metadata_sha256': hashlib.sha256(raw_metadata).hexdigest(),
                           'windows_sha256': hashlib.sha256(raw_windows).hexdigest()})
    return data, {'model_fingerprint_sha256': _model_fingerprint(config),
                  'class_map_sha256': canonical_hash(classes), 'runs': provenance}


def occupancy(recording, windows):
    """Fractional union occupancy of exact original-sample event intervals per bin."""
    clock = AudioClock(recording['sample_rate'], recording['sample_frames'], recording.get('channels', 1))
    targets = np.zeros((len(windows), 2), dtype=np.float32)
    for column, category in enumerate(CATEGORIES):
        intervals = sorted((event['start_sample'], event['end_sample']) for event in recording['events'] if event['category'] == category)
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        for i, window in enumerate(windows):
            start, end = clock.bounds(window['start_seconds'], window['end_seconds'])
            if end <= start:
                raise ValueError('Native output bin has no valid original samples')
            targets[i, column] = sum(max(0, min(end, b)-max(start, a)) for a, b in merged)/(end-start)
    return targets


def prepare_training(references, data):
    lookup = validate_manifest(references)
    train_ids = [rid for rid, rec in lookup.items() if rec['split'] == 'train']
    validation_ids = [rid for rid, rec in lookup.items() if rec['split'] == 'validation']
    if not train_ids or not validation_ids:
        raise ValueError('Distinct training and validation sources are required')
    feature_rows = np.concatenate([data[rid]['features'] for rid in train_ids])
    mean = feature_rows.mean(axis=0)
    std = np.maximum(feature_rows.std(axis=0), .1)
    target_rows = np.concatenate([occupancy(lookup[rid], data[rid]['windows']) for rid in train_ids])
    positives = target_rows.sum(axis=0)
    if np.any(positives <= 0):
        raise ValueError('Training requires positive strong examples of both output categories')
    positive_weights = (len(target_rows)-positives)/positives
    return train_ids, validation_ids, mean, std, positive_weights.astype(np.float32)


def score_head(model, data, rid, mean, std):
    import torch
    features = (data[rid]['features']-mean)/std
    with torch.inference_mode():
        values = torch.sigmoid(model(torch.from_numpy(features.T[None])))[0].T.numpy().astype(float)
    return [{**{k: v for k, v in window.items() if k != 'scores'}, 'scores': values[i].tolist()}
            for i, window in enumerate(data[rid]['windows'])]


def predict_recording(recording, windows, threshold):
    return propose(recording['recording_id'],
                   AudioClock(recording['sample_rate'], recording['sample_frames'], recording.get('channels', 1)),
                   windows, CLASS_ROWS, CATEGORY_MIDS, {category: threshold for category in CATEGORIES})


def masked_bce(logits, targets, mask, positive_weights):
    """BCE over valid temporal bins only; padding receives exactly zero gradient."""
    import torch
    if (logits.ndim != 3 or logits.shape[1] != 2 or targets.shape != logits.shape
            or mask.shape != (logits.shape[0], 1, logits.shape[2])
            or positive_weights.shape != (2,) or not torch.isfinite(mask).all()
            or not torch.all((mask == 0) | (mask == 1)) or mask.sum() <= 0):
        raise ValueError('Invalid temporal-head masked batch')
    values = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=positive_weights[None, :, None], reduction='none')
    return (values*mask).sum()/(mask.sum()*2)


def fit_head(references, data, *, max_epochs=200, max_seconds=120):
    import torch
    if max_epochs != 200 or max_seconds != 120:
        raise ValueError('The exploratory pilot protocol is fixed before test evaluation')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    train_ids, validation_ids, mean, std, positive_weights = prepare_training(references, data)
    lookup = validate_manifest(references)
    size = max(len(data[rid]['windows']) for rid in train_ids)
    inputs = np.zeros((len(train_ids), 527, size), dtype=np.float32)
    targets = np.zeros((len(train_ids), 2, size), dtype=np.float32)
    mask = np.zeros((len(train_ids), 1, size), dtype=np.float32)
    for i, rid in enumerate(train_ids):
        length = len(data[rid]['windows'])
        inputs[i, :, :length] = ((data[rid]['features']-mean)/std).T
        targets[i, :, :length] = occupancy(lookup[rid], data[rid]['windows']).T
        mask[i, :, :length] = 1
    x, y, valid = [torch.from_numpy(values) for values in (inputs, targets, mask)]
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    history, best, best_rank = [], None, None
    started = time.monotonic()
    completed_epochs = 0
    for epoch in range(1, max_epochs+1):
        if time.monotonic()-started >= max_seconds:
            break
        model.train()
        optimizer.zero_grad()
        logits = model(x)
        loss = masked_bce(logits, y, valid, torch.from_numpy(positive_weights))
        if not torch.isfinite(loss):
            raise ValueError('Temporal-head loss became nonfinite')
        loss.backward()
        optimizer.step()
        completed_epochs = epoch
        if epoch != 1 and epoch % 10:
            continue
        model.eval()
        windows = {rid: score_head(model, data, rid, mean, std) for rid in validation_ids}
        checks = []
        for threshold in THRESHOLDS:
            predictions = [event for rid in validation_ids for event in predict_recording(lookup[rid], windows[rid], threshold)]
            report = evaluate_events(references, predictions, split='validation',
                                     onset_tolerance_seconds='.2', offset_tolerance_seconds='.2')
            metrics = report['micro']
            checks.append({'threshold': threshold, 'micro': metrics})
            rank = (metrics['f1'] or 0, metrics['precision'] or 0, -metrics['false_positive'], -epoch)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = {'epoch': epoch, 'threshold': threshold, 'validation_report': report,
                        'state': {key: value.detach().clone().numpy() for key, value in model.state_dict().items()}}
        history.append({'epoch': epoch, 'loss': float(loss.detach()), 'validation': checks})
        print(json.dumps({'epoch': epoch, 'loss': float(loss.detach()), 'best_epoch': best['epoch'],
                          'best_validation_micro': best['validation_report']['micro']}), flush=True)
    if best is None:
        raise ValueError('No validation checkpoint completed within the training budget')
    return {'best': best, 'mean': mean, 'std': std, 'positive_weights': positive_weights,
            'train_ids': train_ids, 'validation_ids': validation_ids, 'history': history,
            'epochs_completed': completed_epochs, 'wall_seconds': time.monotonic()-started}


def save_head(directory, fitted, references, provenance):
    directory = Path(directory)
    arrays = {'mean': fitted['mean'], 'std': fitted['std'], 'positive_weights': fitted['positive_weights'],
              **{'state_'+key.replace('.', '__'): value for key, value in fitted['best']['state'].items()}}
    path = directory/'weights.npz'
    with path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    weights_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'schema_version': '1.0', 'head_version': HEAD_VERSION, 'weights_sha256': weights_hash,
            'model_provenance': provenance, 'partition_sha256': canonical_hash(references),
            'train_recording_ids': fitted['train_ids'], 'validation_recording_ids': fitted['validation_ids'],
            'seen_source_group_ids': sorted({group for rec in references['recordings'] for group in rec['source_group_ids']}),
            'seen_source_sha256': sorted({rec['source_sha256'] for rec in references['recordings']}),
            'best_epoch': fitted['best']['epoch'], 'threshold': fitted['best']['threshold'],
            'architecture': {'input_features': 527, 'hidden_channels': 16, 'temporal_kernel': 5, 'outputs': list(CATEGORIES)},
            'preprocessing': 'clip scores[1e-5,1-1e-5], logit, train-only mean/std with minstd0.1',
            'positive_weights': fitted['positive_weights'].tolist(), 'native_grid_seconds': '.32',
            'training_budget_seconds': 120, 'epochs_completed': fitted['epochs_completed'],
            'training_wall_seconds': fitted['wall_seconds'], 'seed': 0, 'cpu_threads': 2,
            'validation_report': fitted['best']['validation_report'], 'history': fitted['history'],
            'generalization_status': 'exploratory_repartition_of_previous_postprocessor_validation_data'}


def load_head(directory, provenance):
    import torch
    directory = Path(directory)
    report_path, path = directory/'head.json', directory/'weights.npz'
    if report_path.stat().st_size > MAX_RUN_BYTES or path.stat().st_size > 2*1024*1024:
        raise ValueError('Head artifact exceeds the bounded pilot shape budget')
    report = json.loads(report_path.read_text())
    if (report.get('schema_version') != '1.0' or report.get('head_version') != HEAD_VERSION
            or report.get('architecture') != {'input_features': 527, 'hidden_channels': 16, 'temporal_kernel': 5, 'outputs': list(CATEGORIES)}
            or report.get('threshold') not in THRESHOLDS or type(report.get('threshold')) is bool
            or type(report.get('best_epoch')) is not int or not 1 <= report['best_epoch'] <= 200
            or hashlib.sha256(path.read_bytes()).hexdigest() != report.get('weights_sha256')
            or provenance['model_fingerprint_sha256'] != report['model_provenance']['model_fingerprint_sha256']
            or provenance['class_map_sha256'] != report['model_provenance']['class_map_sha256']):
        raise ValueError('Head weights/model/class-map provenance mismatch')
    import zipfile
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != 7 or sum(entry.file_size for entry in entries) > 2*1024*1024:
            raise ValueError('Expanded head arrays exceed the fixed shape budget')
    partition_path = directory/'partition.json'
    if not partition_path.is_file() or partition_path.stat().st_size > MAX_RUN_BYTES:
        raise ValueError('Missing or oversized frozen training partition')
    partition = json.loads(partition_path.read_text())
    if canonical_hash(partition) != report.get('partition_sha256'):
        raise ValueError('Frozen partition hash differs from the trained artifact')
    # Verify partition membership facts only; reference events are not used for inference.
    records = partition.get('recordings')
    if not isinstance(records, list) or not records:
        raise ValueError('Invalid frozen training partition')
    train_ids = [rec['recording_id'] for rec in records if rec['split'] == 'train']
    validation_ids = [rec['recording_id'] for rec in records if rec['split'] == 'validation']
    if (train_ids != report.get('train_recording_ids') or validation_ids != report.get('validation_recording_ids')
            or len(train_ids)+len(validation_ids) != len(records)
            or len(set(train_ids+validation_ids)) != len(records)):
        raise ValueError('Frozen train/validation membership is inconsistent')
    groups = sorted({group for rec in records for group in rec['source_group_ids']})
    digests = sorted({rec['source_sha256'] for rec in records})
    if groups != report.get('seen_source_group_ids') or digests != report.get('seen_source_sha256'):
        raise ValueError('Frozen source membership is inconsistent')
    train_groups = {group for rec in records if rec['split'] == 'train' for group in rec['source_group_ids']}
    validation_groups = {group for rec in records if rec['split'] == 'validation' for group in rec['source_group_ids']}
    if train_groups & validation_groups:
        raise ValueError('Frozen partition leaks sources between train and validation')
    model = make_model()
    with np.load(path, allow_pickle=False) as arrays:
        expected = {'mean', 'std', 'positive_weights'} | {'state_'+key.replace('.', '__') for key in model.state_dict()}
        if set(arrays.files) != expected:
            raise ValueError('Head array names differ from the fixed architecture')
        mean, std = arrays['mean'], arrays['std']
        weights = arrays['positive_weights']
        if weights.shape != (2,) or weights.dtype != np.float32 or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError('Invalid frozen positive-class weights')
        if (mean.shape != (527,) or std.shape != (527,) or mean.dtype != np.float32 or std.dtype != np.float32
                or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or np.any(std < .1)):
            raise ValueError('Invalid frozen normalization')
        state = {}
        for key, tensor in model.state_dict().items():
            value = arrays['state_'+key.replace('.', '__')]
            if value.shape != tuple(tensor.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError('Invalid frozen head parameter shape/value')
            state[key] = torch.from_numpy(value.copy())
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, mean, std, report
