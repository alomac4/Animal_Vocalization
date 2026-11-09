import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from backend.audio_visual.detection_cache import (
    CacheFormatError, CacheLimits, DetectionCacheReader, validate_frame,
    write_detection_cache,
)


SOURCE_HASH = hashlib.sha256(b'synthetic contract fixture, not media').hexdigest()


def header(**changes):
    result = {'kind': 'detection_cache_header', 'schema_version': '1.0',
              'recording_id': 'rec_fixture', 'run_id': 'run_original',
              'source_sha256': SOURCE_HASH, 'detector_weights_sha256': 'a'*64,
              'detector_config_sha256': 'b'*64, 'detector_class_map_sha256': 'c'*64,
              'detector_version': 'fixture.1', 'seed': 0,
              'frame_count': 3, 'width': 640, 'height': 480,
              'coordinate_space': 'original_decoded_video_pixels',
              'frame_space': 'original_decoded_presentation_order',
              'identity_space': 'unassigned_detections'}
    result.update(changes)
    return result


def frames():
    return [{'kind': 'frame', 'frame_index': index, 'pts': pts, 'time_base': '1/1000',
             'presentation_duration': duration,
             'detections': [{'detection_id': f'det_{index}_0', 'category': 'dog',
                             'score': .8, 'box': [.25, 0, 100, 120]}] if index != 1 else []}
            for index, (pts, duration) in enumerate(((100, '1/25'), (140, '3/50'), (200, '1/25')))]


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'cache.jsonl'

    def reader(self, path=None, **kwargs):
        return DetectionCacheReader(path or self.path, expected_source_sha256=SOURCE_HASH,
                                    expected_recording_id='rec_fixture', **kwargs)

    def create(self, rows=None, metadata=None, **kwargs):
        return write_detection_cache(self.path, metadata or header(),
                                     frames() if rows is None else rows, **kwargs)

    def change_line(self, index, change):
        lines = self.path.read_text().splitlines()
        item = json.loads(lines[index])
        change(item)
        lines[index] = json.dumps(item)
        self.path.write_text('\n'.join(lines) + '\n')

    def test_roundtrip_deterministic_and_empty_frame_replay(self):
        summary = self.create(rows=iter(frames()))
        second = self.root / 'same.jsonl'
        other = write_detection_cache(second, header(), iter(frames()))
        self.assertEqual(self.path.read_bytes(), second.read_bytes())
        self.assertEqual(summary.cache_sha256, other.cache_sha256)
        calls = []
        with self.reader(expected_cache_sha256=summary.cache_sha256) as reader:
            self.assertEqual(reader.header['frame_space'], 'original_decoded_presentation_order')
            for frame in reader:
                # An offline tracker consumer receives EVERY frame, even empty.
                calls.append((frame['frame_index'], len(frame['detections'])))
        self.assertEqual(calls, [(0, 1), (1, 0), (2, 1)])
        self.assertEqual(reader.summary, summary)
        self.assertEqual(summary.frame_count, 3)
        self.assertEqual(summary.detection_count, 2)
        self.assertEqual(summary.cache_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_observation_hash_ignores_run_presentation_metadata(self):
        first = self.create()
        second = write_detection_cache(self.root / 'second.jsonl', header(run_id='run_second'), frames())
        self.assertEqual(first.observation_sha256, second.observation_sha256)
        self.assertEqual(first.pts_sha256, second.pts_sha256)
        self.assertNotEqual(first.cache_sha256, second.cache_sha256)

    def test_missing_duplicate_skipped_or_extra_frames_are_rejected(self):
        original = frames()
        for rows in (original[:2], original + [original[-1]], [original[0], original[0], original[2]],
                     [original[0], original[2]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.create(rows)
            self.assertFalse(self.path.exists())
            self.assertEqual(list(self.root.glob('.detection-cache-*')), [])

    def test_duplicate_detection_and_different_identity_spaces_rejected(self):
        rows = frames()
        rows[0]['detections'].append(copy.deepcopy(rows[0]['detections'][0]))
        with self.assertRaisesRegex(ValueError, 'Detection ID'):
            self.create(rows)
        rows = frames()
        rows[2]['detections'][0]['detection_id'] = 'det_0_0'
        with self.assertRaises(ValueError):
            self.create(rows)
        rows = frames()
        rows[0]['detections'][0]['tracklet_id'] = 'track_1'
        with self.assertRaises(ValueError):
            self.create(rows)
        with self.assertRaises(ValueError):
            self.create(metadata=header(identity_space='display_ids'))

    def test_invalid_schema_provenance_and_coordinates(self):
        for change in ({'schema_version': '2.0'}, {'source_sha256': 'bad'},
                       {'frame_count': True}, {'run_id': '../escape'}, {'seed': 2**64},
                       {'coordinate_space': 'rendered_video_pixels'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.create(metadata=header(**change))
        for box in ([0, 0, 641, 120], [10, 0, 0, 100], [0, 0, float('nan'), 10],
                    [False, 0, 100, 100]):
            rows = frames()
            rows[0]['detections'][0]['box'] = box
            with self.subTest(box=box), self.assertRaises(ValueError):
                self.create(rows)
        for score in (True, float('inf'), -1, 1.1):
            rows = frames()
            rows[0]['detections'][0]['score'] = score
            with self.subTest(score=score), self.assertRaises(ValueError):
                self.create(rows)

    def test_invalid_clocks_and_untrusted_paths(self):
        for change in ({'pts': True}, {'pts': 2**64}, {'time_base': '1e999999999'},
                       {'time_base': 'NaN'}, {'presentation_duration': '0'},
                       {'crop_path': '../../outside.wav'}):
            rows = frames()
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.create(rows)
        rows = frames()
        rows[1]['pts'] = 139  # Positive duration now overlaps previous presentation.
        with self.assertRaises(ValueError):
            self.create(rows)
        rows = frames()
        rows[1]['pts'] = 140000
        rows[1]['time_base'] = '1/1000000'
        with self.assertRaises(ValueError):
            self.create(rows)
        rows = frames()
        rows[2]['pts'] = 100
        with self.assertRaises(ValueError):
            self.create(rows)

    def test_wrong_source_recording_and_file_hash(self):
        self.create()
        for source, rid in (('0'*64, 'rec_fixture'), (SOURCE_HASH, 'rec_other')):
            with self.assertRaisesRegex(ValueError, 'provenance'):
                with DetectionCacheReader(self.path, expected_source_sha256=source,
                                          expected_recording_id=rid):
                    pass
        with self.assertRaisesRegex(ValueError, 'checksum'):
            with self.reader(expected_cache_sha256='0'*64) as reader:
                list(reader)
        self.assertIsNone(reader.summary)

    def test_resource_limits_on_import_and_export(self):
        for limits in (CacheLimits(max_frames=2), CacheLimits(max_dimension=100),
                       CacheLimits(max_line_bytes=40), CacheLimits(max_cache_bytes=700)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                self.create(limits=limits)
            self.assertFalse(self.path.exists())
        rows = frames()
        rows[0]['detections'].append({'detection_id': 'det_0_1', 'category': 'dog',
                                     'score': .7, 'box': [200, 0, 300, 120]})
        with self.assertRaises(ValueError):
            self.create(rows, limits=CacheLimits(max_detections_per_frame=1))
        summary = self.create()
        for limits in (CacheLimits(max_cache_bytes=summary.cache_bytes - 1), CacheLimits(max_line_bytes=50)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                with self.reader(limits=limits):
                    pass

    def test_tampering_truncation_extra_data_and_duplicate_json_keys(self):
        self.create()
        original = self.path.read_bytes()
        corruptions = [original.rsplit(b'\n', 2)[0] + b'\n', original[:-1], original + b'\n',
                       original.replace(b'"frame_index":0', b'"frame_index":0,"frame_index":0', 1),
                       original.replace(b'"score":0.8', b'"score":NaN', 1)]
        for content in corruptions:
            self.path.write_bytes(content)
            with self.subTest(content=content[-50:]), self.assertRaises(ValueError):
                with self.reader() as reader:
                    list(reader)
            self.assertIsNone(reader.summary)
        self.path.write_bytes(original)
        self.change_line(1, lambda row: row['detections'][0].update(score=.9))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            with self.reader() as reader:
                list(reader)

    def test_unknown_fields_and_boolean_footer_counts_are_not_accepted(self):
        self.create(metadata=header(frame_count=1), rows=frames()[:1])
        self.change_line(-1, lambda row: row.update(frame_count=True))
        with self.assertRaises(ValueError):
            with self.reader() as reader:
                list(reader)
        self.path.unlink()
        self.create()
        self.change_line(0, lambda row: row.update(schema_version='future'))
        with self.assertRaisesRegex(ValueError, 'schema'):
            with self.reader():
                pass

    def test_early_stop_drains_and_validation_errors_cannot_be_suppressed(self):
        self.create()
        with self.reader() as reader:
            self.assertEqual(next(iter(reader))['frame_index'], 0)
            self.assertIsNone(reader.summary)
        self.assertEqual(reader.summary.frame_count, 3)
        self.change_line(-1, lambda row: row.update(detection_count=999))
        with self.assertRaises(ValueError):
            with self.reader() as reader:
                next(iter(reader))
        with self.assertRaises(ValueError):
            with self.reader() as reader:
                try:
                    list(reader)
                except ValueError:
                    pass
        self.assertIsNone(reader.summary)

    def test_existing_file_and_dangling_symlink_are_never_overwritten(self):
        self.path.write_bytes(b'owner data')
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(self.path.read_bytes(), b'owner data')
        self.path.unlink()
        self.path.symlink_to(self.root / 'absent')
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertTrue(self.path.is_symlink())
        with self.assertRaises(OSError):
            with self.reader():
                pass

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'Named pipes unavailable')
    def test_fifo_is_rejected_without_blocking(self):
        os.mkfifo(self.path)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            with self.reader():
                pass

    def test_atomic_publish_race_keeps_winning_complete_file(self):
        barrier = threading.Barrier(2, timeout=5)
        actual_link = os.link
        results, errors = [], []

        def competing_link(*args, **kwargs):
            barrier.wait()
            return actual_link(*args, **kwargs)

        def writer(run_id):
            try:
                results.append(write_detection_cache(self.path, header(run_id=run_id), frames()))
            except FileExistsError as exc:
                errors.append(exc)

        with mock.patch('backend.audio_visual.detection_cache.os.link', side_effect=competing_link):
            threads = [threading.Thread(target=writer, args=(f'run_{i}',)) for i in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())
        self.assertEqual((len(results), len(errors)), (1, 1))
        with self.reader(expected_cache_sha256=results[0].cache_sha256) as reader:
            list(reader)
        self.assertEqual(reader.summary, results[0])
        self.assertEqual(list(self.root.glob('.detection-cache-*')), [])


if __name__ == '__main__':
    unittest.main()
