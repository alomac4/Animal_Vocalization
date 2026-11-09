"""Bounded metadata-only AVATAR dog-source survey; no videos or training.

Reads exact HTTP206 ranges from the pinned metadata ZIP. A small fixed header
allowance permits one request per JSON member; only its exact deflate member is
extracted and checked. Other bytes in that bounded allowance are discarded.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import struct
import threading
import urllib.request
import zlib

REVISION = 'a7f0146ff704799d044133e61137836cacc1c233'
URL = f'https://huggingface.co/datasets/mipal/AVATAR/resolve/{REVISION}/metadata.zip'
ARCHIVE_BYTES = 1624245410
NETWORK_CAP = 2_000_000
EXTRA_HEADER_ALLOWANCE = 256
CLIP = re.compile(r'[A-Za-z0-9_-]{11}_[0-9]{5}')
MIN_MULTI_SOURCE_GROUPS = 12


class BoundedRanges:
    def __init__(self):
        self.lock = threading.Lock()
        self.reserved = 0
        self.received = 0

    def read(self, start, length):
        if start < 0 or length <= 0 or start + length > ARCHIVE_BYTES:
            raise ValueError('Invalid pinned archive range')
        with self.lock:
            # One excess byte is reserved before a request, so a malformed
            # response cannot make concurrent reads overrun the total cap.
            if self.reserved + length + 1 > NETWORK_CAP:
                raise ValueError('Metadata survey network budget exceeded')
            self.reserved += length + 1
        request = urllib.request.Request(URL, headers={
            'Range': f'bytes={start}-{start+length-1}', 'Accept-Encoding': 'identity'})
        with urllib.request.urlopen(request, timeout=40) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{start+length-1}/{ARCHIVE_BYTES}':
                raise ValueError('Server did not honor exact bounded range')
            data = response.read(length + 1)
        with self.lock:
            self.received += len(data)
        if len(data) != length:
            raise ValueError('Unexpected exact-range response size')
        return data


def extract_member(entry, root, reader):
    name = entry['name']
    parts = name.split('/')
    if len(parts) != 2 or not CLIP.fullmatch(parts[0]) or not re.fullmatch(r'[0-9]{5}\.json', parts[1]):
        raise ValueError('Unsupported annotation member name')
    if entry['method'] != 8 or not 0 < entry['size'] <= 131072 or not 0 < entry['compressed'] <= 65536:
        raise ValueError('Unsupported annotation compression or expansion')
    # Keep byte-exact archive members separate from earlier parsed/pretty-printed
    # example annotations, whose equivalent JSON is not the original CRC input.
    target = root / 'survey-annotations' / parts[0] / parts[1]
    if target.is_symlink() or any(p.is_symlink() for p in (target.parent, target.parent.parent)):
        raise ValueError('Annotation cache cannot use symlinks')
    cached = target.exists()
    if cached:
        if target.stat().st_size != entry['size']:
            raise ValueError('Cached annotation size mismatch')
        data = target.read_bytes()
    else:
        length = 30 + len(name.encode('utf-8')) + EXTRA_HEADER_ALLOWANCE + entry['compressed']
        block = reader.read(entry['offset'], length)
        header = struct.unpack_from('<4s5H3I2H', block)
        if header[0] != b'PK\x03\x04' or header[2] & 1 or header[3] != entry['method'] or header[-1] > EXTRA_HEADER_ALLOWANCE:
            raise ValueError('Unsupported ZIP local header')
        if block[30:30+header[-2]].decode('utf-8') != name:
            raise ValueError('ZIP filename mismatch')
        start = 30 + header[-2] + header[-1]
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(block[start:start+entry['compressed']], entry['size'] + 1)
        if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
            raise ValueError('Incomplete bounded deflate member')
    if len(data) != entry['size'] or zlib.crc32(data) & 0xffffffff != entry['crc']:
        raise ValueError('Annotation member size/CRC mismatch')
    parsed = json.loads(data)
    if (not isinstance(parsed, dict) or parsed.get('frame_number') != int(parts[1][:-5])
            or parsed.get('video_id') != parts[0].rsplit('_', 1)[0] + '_' + str(int(parts[0].rsplit('_', 1)[1]))
            or not isinstance(parsed.get('annotations'), list) or len(parsed['annotations']) > 256):
        raise ValueError('Annotation frame/clip identity mismatch')
    if not cached:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.json.part')
        temporary.write_bytes(data)
        temporary.replace(target)
    summary = {'clip': parts[0], 'source_id': parts[0].rsplit('_', 1)[0],
               'frame_number': parsed['frame_number'], 'member': name,
               'sha256': hashlib.sha256(data).hexdigest(), 'cached': cached,
               'annotations': [{k: row.get(k) for k in ('audio_visual_category', 'task', 'bbox')}
                               for row in parsed['annotations']]}
    return summary


def survey(root, directory):
    candidates_file = root / 'additional-dog-source-candidates.json'
    candidates = json.loads(candidates_file.read_text())
    clips = {row['clip'] for row in candidates}
    if len(candidates) != 68 or len(clips) != 68 or any(not CLIP.fullmatch(c) for c in clips):
        raise ValueError('Expected the fixed68clip candidate survey')
    entries = [row for row in json.loads(directory.read_text())
               if row['name'].split('/')[0] in clips and row['name'].endswith('.json')]
    if len({row['name'] for row in entries}) != len(entries):
        raise ValueError('Duplicate annotation entries')
    required = sum(31 + len(row['name'].encode()) + EXTRA_HEADER_ALLOWANCE + row['compressed'] for row in entries)
    if required > NETWORK_CAP:
        raise ValueError('Survey cannot fit the declared network cap')
    reader = BoundedRanges()
    frames, errors = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(extract_member, entry, root, reader): entry for entry in entries}
        for future in as_completed(futures):
            try:
                frames.append(future.result())
            except Exception as exc:
                # Do not record redirect/signed URLs or arbitrary server text.
                errors.append({'member': futures[future]['name'], 'error_type': type(exc).__name__})
    frames.sort(key=lambda r: (r['clip'], r['frame_number']))
    by_clip = defaultdict(list)
    for row in frames:
        by_clip[row['clip']].append(row)
    summaries, multi_sources = [], set()
    for clip in sorted(clips):
        rows = by_clip[clip]
        bark = [(r, a) for r in rows for a in r['annotations'] if a['audio_visual_category'] == 'Bark']
        multi = [r for r in rows if any(a['audio_visual_category'] == 'Bark' and a['task'] == 'Multi-Entity' for a in r['annotations'])]
        if multi:
            multi_sources.add(clip.rsplit('_', 1)[0])
        summaries.append({'clip': clip, 'source_id': clip.rsplit('_', 1)[0], 'frames': len(rows),
                          'bark_annotations': len(bark), 'bark_frames': len({r['frame_number'] for r, a in bark}),
                          'bark_multientity_frames': len(multi),
                          'bark_task_counts': dict(Counter(a['task'] for r, a in bark))})
    complete = not errors and len(frames) == len(entries)
    source_partition = None
    if complete and len(multi_sources) >= MIN_MULTI_SOURCE_GROUPS:
        ordered = sorted(multi_sources, key=lambda s: hashlib.sha256(('avatar_dog_source_pilot_v1:' + s).encode()).hexdigest())
        validation_count = max(2, len(ordered) // 5)
        test_count = validation_count
        source_partition = {'purpose': 'future development partition only; no trained model or heldout metrics',
                            'source_id_unit': 'original YouTube ID including all temporal clips',
                            'test': ordered[:test_count], 'validation': ordered[test_count:test_count+validation_count],
                            'train': ordered[test_count+validation_count:]}
    return {'dataset': 'mipal/AVATAR', 'revision': REVISION, 'declared_license': 'cc-by-4.0',
            'annotation_provenance': 'publisher model-assisted human-verified sampled sounding-instance boxes',
            'annotation_cache_directory': 'survey-annotations',
            'candidate_file_sha256': hashlib.sha256(candidates_file.read_bytes()).hexdigest(),
            'metadata_directory_sha256': hashlib.sha256(directory.read_bytes()).hexdigest(),
            'network_payload_bytes': reader.received, 'network_reserved_upper_bound_bytes': reader.reserved,
            'network_cap_bytes': NETWORK_CAP, 'concurrent_request_limit': 4,
            'request_strategy': 'one exact206 range/member with256byte extra-header allowance; only exact deflate payload extracted',
            'complete': complete, 'candidate_clips': len(clips), 'candidate_source_ids': len({r.rsplit('_',1)[0] for r in clips}),
            'annotation_members_expected': len(entries), 'annotation_members_verified': len(frames), 'errors': errors,
            'clips': summaries, 'frames': frames,
            'unique_bark_multientity_source_ids': sorted(multi_sources),
            'predeclared_partition_minimum_multientity_source_groups': MIN_MULTI_SOURCE_GROUPS,
            'future_source_partition': source_partition,
            'negative_label_policy': 'No generic missing box or detector output becomes a trusted silent-dog label. Multi-Entity is eligible only for sampled source-selection evaluation with independently verified same-category candidate identity/completeness.',
            'videos_downloaded': False, 'training_started': False, 'serving_changed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Survey output must be new')
    result = survey(args.root, args.directory)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('complete', 'candidate_clips', 'candidate_source_ids',
                     'annotation_members_verified', 'network_payload_bytes')}))
    print('Bark Multi-Entity source groups:', len(result['unique_bark_multientity_source_ids']))


if __name__ == '__main__':
    main()
