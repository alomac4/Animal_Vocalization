"""Synthetic score/clock contracts for optional app bark proposals, not accuracy."""
import unittest
import threading

from backend.audio_visual.bark_results import bark_analysis, _panns_classes, MAX_PUBLIC_BARK_EVENTS
from backend.audio_visual.media import Cancelled


def inspected(*, audio_start=0, video_start=0, duration=10, container_start='0'):
    return {'audio': {'stream_index': 1, 'sample_rate': 1000, 'channels': 1,
                      'decoded_sample_frames': duration * 1000, 'decoded_start_pts': audio_start * 1000,
                      'time_base': '1/1000', 'clock_status': 'available'},
            'video_pts': [{'index': 0, 'pts': video_start * 1000, 'time_base': '1/1000', 'duration': str(duration)}],
            'container_start_seconds': container_start}


def window(start, end, **scores):
    mids = {'bark': '/m/05tny_', 'bow_wow': '/m/07rc7d9', 'dog': '/m/0bt9lr',
            'growl': '/m/0ghcn6', 'howl': '/m/07qf0zm', 'yip': '/m/07r_k2n', 'cat': '/m/01yrx'}
    classes = _panns_classes()
    values = [0.] * len(classes)
    for name, value in scores.items():
        values[next(i for i, row in enumerate(classes) if row['mid'] == mids[name])] = value
    return {'start_seconds': start, 'end_seconds': end, 'scores': values}


class AppBarkResultTests(unittest.TestCase):
    def test_cancelled_window_reduction_does_not_publish_results(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(Cancelled):
            bark_analysis(inspected(), {'model': 'panns'}, [window('0', '1', bark=.8)], cancel=stop)

    def test_bark_and_bow_wow_route_without_generic_parent_and_merge_overlaps(self):
        result = bark_analysis(inspected(), {'model': 'panns'},
                               [window('0', '1', bark=.8), window('1/2', '3/2', bow_wow=.6), window('3', '4', bark=.7)])
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['bark_count'], 2)
        self.assertEqual([(r['start_seconds'], r['end_seconds']) for r in result['events']], [(0., 1.5), (3., 4.)])
        self.assertEqual(result['calibration_status'], 'uncalibrated')
        self.assertFalse(result['physical_alignment_verified'])
        self.assertTrue(all(r['source_status'] == 'unknown' for r in result['events']))
        self.assertNotIn('confidence', str(result))
        self.assertEqual(result['seek_status'], 'available')
        self.assertEqual(result['seek_target'], 'original_video')
        self.assertEqual([r['seek_seconds'] for r in result['events']], [0., 3.])

    def test_generic_dog_and_other_dog_calls_are_not_barks(self):
        result = bark_analysis(inspected(), {'model': 'panns'},
                               [window('0', '1', dog=.99, growl=.99, howl=.99, yip=.99, cat=.99)])
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['bark_count'], 0)
        self.assertEqual(result['events'], [])

    def test_audio_and_video_nonzero_origins_are_not_conflated(self):
        result = bark_analysis(inspected(audio_start=5, video_start=3), {'model': 'panns'}, [window('0', '1', bark=.8)])
        self.assertEqual(result['events'][0]['start_seconds'], 2.)
        self.assertEqual(result['events'][0]['end_seconds'], 3.)
        self.assertEqual(result['timestamp_reference'], 'original_video_start')
        self.assertEqual(result['timeline_duration_seconds'], 10.)
        self.assertEqual(result['seek_status'], 'unavailable')
        self.assertIsNone(result['events'][0]['seek_seconds'])

    def test_unknown_nonzero_or_invalid_container_origins_disable_seeking(self):
        for container in (None, '2', '-1/10', 'nan', False):
            with self.subTest(container=container):
                result = bark_analysis(inspected(container_start=container), {'model': 'panns'}, [window('2', '3', bark=.8)])
                self.assertEqual(result['events'][0]['start_seconds'], 2.)
                self.assertEqual(result['seek_status'], 'unavailable')
                self.assertIsNone(result['events'][0]['seek_seconds'])

    def test_padding_and_prevideo_audio_are_clamped_to_actual_clocks(self):
        result = bark_analysis(inspected(), {'model': 'panns'}, [window('19/2', '11', bark=.8)])
        self.assertEqual(result['events'][0]['end_seconds'], 10.)
        result = bark_analysis(inspected(audio_start=2, video_start=5), {'model': 'panns'},
                               [window('0', '1', bark=.8), window('5/2', '4', bark=.8)])
        self.assertEqual(result['events'], [{'start_seconds': 0., 'end_seconds': 1., 'source_status': 'unknown', 'seek_seconds': None}])

    def test_missing_discontinuous_unsupported_and_empty_outputs_are_not_zero_barks(self):
        no_audio = inspected()
        no_audio['audio'] = None
        result = bark_analysis(no_audio, {'model': 'panns'}, [])
        self.assertEqual(result['status'], 'missing_audio')
        self.assertEqual(result['audio_status'], 'missing_audio')
        self.assertIsNone(result['bark_count'])
        self.assertEqual(result['seek_status'], 'unavailable')
        broken = inspected()
        broken['audio']['clock_status'] = 'discontinuous'
        for metadata, config, windows in [(broken, {'model': 'panns'}, [window('0', '1', bark=.8)]),
                                          (inspected(), {}, [window('0', '1', bark=.8)]),
                                          (inspected(), {'model': 'panns'}, [])]:
            result = bark_analysis(metadata, config, windows)
            self.assertEqual(result['status'], 'unavailable')
            self.assertIsNone(result['bark_count'])

    def test_audio_only_clock_is_explicit_and_native_sed_boundaries_stay_unvalidated(self):
        metadata = inspected(audio_start=7)
        metadata['video_pts'] = []
        result = bark_analysis(metadata, {'model': 'panns_sed'}, [window('0', '8/25', bark=.8)])
        self.assertEqual(result['timestamp_reference'], 'selected_audio_start')
        self.assertEqual(result['events'][0]['start_seconds'], 0.)
        self.assertEqual(result['boundary_status'], 'sed_native_grid_unvalidated')
        self.assertEqual(result['seek_status'], 'unavailable')
        self.assertIsNone(result['events'][0]['seek_seconds'])

    def test_event_preview_cap_preserves_total_and_exposes_truncation(self):
        count = MAX_PUBLIC_BARK_EVENTS + 2
        result = bark_analysis(inspected(duration=count * 2), {'model': 'panns'},
                               [window(str(i * 2), str(i * 2 + 1), bark=.8) for i in range(count)])
        self.assertEqual(result['bark_count'], count)
        self.assertEqual(len(result['events']), MAX_PUBLIC_BARK_EVENTS)
        self.assertTrue(result['events_truncated'])
        # The private detection gate needs every interval, never the public preview.
        complete = bark_analysis(inspected(duration=count * 2), {'model': 'panns'},
                                 [window(str(i * 2), str(i * 2 + 1), bark=.8) for i in range(count)], limit=None)
        self.assertEqual((len(complete['events']), complete['events_truncated']), (count, False))
        for limit in (-1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                bark_analysis(inspected(), {'model': 'panns'}, [window('0', '1', bark=.8)], limit=limit)

    def test_malformed_scores_and_time_order_fail_instead_of_claiming_zero(self):
        for rows in [[window('1', '2', bark=.8), window('0', '1', bark=.8)],
                     [window('-1', '1', bark=.8)], [{'start_seconds': '0', 'end_seconds': '1', 'scores': [.9]}]]:
            with self.assertRaises(ValueError):
                bark_analysis(inspected(), {'model': 'panns'}, rows)
        bad = window('0', '1', bark=.8)
        bad['scores'][0] = float('nan')
        with self.assertRaises(ValueError):
            bark_analysis(inspected(), {'model': 'panns'}, [bad])


if __name__ == '__main__':
    unittest.main()
