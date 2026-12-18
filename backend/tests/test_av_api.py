"""Default-off server export integration; synthetic media and injected inference only."""
import asyncio
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
from starlette.requests import Request

from backend.app import create_app
from backend.audio_visual.application import COMPLETION_NAME, EXPORT_NAMES, FAILURE_MESSAGE
from backend.audio_visual.contracts import AudioClock, seconds
from backend.audio_visual.events import propose
from backend.audio_visual.media import Cancelled, inspect_media
from backend.jobs import Job
from backend.settings import Settings


VIDEO = b'unchanged rendered video'


def waveform():
    out = io.BytesIO()
    with wave.open(out, 'wb') as handle:
        handle.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        handle.writeframes(b'\x00\x00' * 4800)
    return out.getvalue()


def render(job, update):
    update(job, status='rendering', progress=None)
    (job.directory / 'result.mp4').write_bytes(VIDEO)
    (job.directory / 'visual-intermediate.txt').write_text('temporary visual data')


def inferred_fixture(source, config_path, cancel):
    """Declared model outputs are test fixtures, not actual animal predictions."""
    metadata = inspect_media(source, cancel=cancel)
    rid = 'rec_' + metadata['source_sha256'][:24]
    metadata.update(recording_id=rid, calibration_status='uncalibrated', config={'audio_to_video_offset_seconds': None})
    audio = metadata['audio']
    metadata['pcm'] = None if audio is None else {'original_sample_rate': audio['sample_rate'],
        'original_channels': audio['channels'], 'original_sample_frames': audio['decoded_sample_frames']}
    events = []
    if audio:
        clock = AudioClock(audio['sample_rate'], audio['decoded_sample_frames'], audio['channels'])
        events = propose(rid, clock, [{'start_seconds': '0', 'end_seconds': '1/10', 'scores': [.8]}],
            [{'index': '0', 'mid': 'fixture-dog', 'display_name': 'Dog'}], {'dog': ['fixture-dog']}, {'dog': .3})
        events[0]['debug_private'] = 'never-publish-unapproved-extra'
    (source.parent / 'raw-model-windows.json').write_text('must be cleaned')
    return metadata, events, [{'raw_scores': 'must never be published'}]


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class AudioVisualAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / 'explicit-audio-config.json'
        self.config.write_text('{}')  # Injected inference avoids all frameworks/weights.
        self.settings = Settings(token='a' * 48, runtime=self.root / 'jobs', weights=self.root / 'weights.pt',
            inference_python=Path('unused-python'), audio_visual_enabled=True, audio_visual_config=self.config)
        self.client = TestClient(create_app(self.settings, render, inferred_fixture))
        self.client.__enter__()
        self.headers = {'Authorization': 'Bearer ' + self.settings.token, 'Content-Type': 'application/octet-stream'}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.assertEqual(list(self.settings.runtime.iterdir()), [])
        self.temp.cleanup()

    def upload(self, content=None):
        response = self.client.post('/jobs', content=waveform() if content is None else content, headers=self.headers)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()['id']

    def ready(self, job_id):
        for _ in range(200):
            result = self.client.get(f'/jobs/{job_id}', headers=self.headers)
            if result.status_code == 200 and result.json()['status'] in ('ready', 'failed'):
                self.assertEqual(result.json()['status'], 'ready', result.text)
                job = self.client.app.state.manager.jobs[job_id]
                if not job.running:
                    return result.json()
            time.sleep(.01)
        self.fail('Fixture job did not complete')

    def test_enabled_exports_authentication_bytes_ranges_and_cleanup(self):
        job_id = self.upload()
        metadata = self.ready(job_id)
        av = metadata['audio_visual']
        self.assertEqual(av['status'], 'ready')
        self.assertEqual(av['event_count'], 1)
        self.assertTrue(av['experimental'])
        self.assertEqual(av['identity_status'], 'not_run')
        self.assertEqual(av['calibration_status'], 'uncalibrated')
        manager = self.client.app.state.manager
        job = manager.jobs[job_id]
        self.assertEqual(job.source_sha256, hashlib.sha256(waveform()).hexdigest())
        self.assertEqual({path.name for path in job.directory.iterdir()},
                         {'result.mp4', COMPLETION_NAME, *EXPORT_NAMES.values()})
        for kind in ('jsonl', 'csv'):
            url = av['exports'][kind]
            self.assertEqual(url, f'/jobs/{job_id}/audio-visual/{kind}')
            self.assertEqual(self.client.get(url).status_code, 401)
            self.assertEqual(self.client.get(url, headers={'Authorization': 'Bearer wrong'}).status_code, 401)
            response = self.client.get(url, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, (job.directory / EXPORT_NAMES[kind]).read_bytes())
            self.assertEqual(response.headers['cache-control'], 'no-store')
            self.assertIn(f'bark_audio_visual.{kind}', response.headers['content-disposition'])
            partial = self.client.get(url, headers={**self.headers, 'Range': 'bytes=0-5'})
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(partial.content, response.content[:6])
            self.assertEqual(job.readers, 0)
        event = json.loads(self.client.get(av['exports']['jsonl'], headers=self.headers).content)
        self.assertNotIn('debug_private', event)
        self.assertIsNone(event['assigned_profile_id'])
        self.assertEqual(event['identity_status'], 'unknown')
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)

    def test_processing_is_conditional_and_ready_waits_for_audio_attempt(self):
        started, release = threading.Event(), threading.Event()
        def delayed(source, config, cancel):
            started.set()
            while not release.wait(.01):
                if cancel.is_set():
                    raise Cancelled('cancelled')
            return inferred_fixture(source, config, cancel)
        self.client.app.state.manager.audio_visual_processor = delayed
        job_id = self.upload()
        self.assertTrue(started.wait(3))
        metadata = self.client.get(f'/jobs/{job_id}', headers=self.headers).json()
        self.assertEqual(metadata['status'], 'rendering')
        self.assertEqual(metadata['audio_visual']['status'], 'processing')
        self.assertEqual(self.client.get(f'/jobs/{job_id}/audio-visual/jsonl', headers=self.headers).status_code, 409)
        release.set()
        self.assertEqual(self.ready(job_id)['audio_visual']['status'], 'ready')

    def test_bark_timestamps_are_inline_on_authenticated_existing_job_poll(self):
        from backend.tests.test_av_bark_results import window
        def processor(source, config, cancel):
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            return metadata, events, [window('0', '1', bark=.8)]
        self.client.app.state.manager.audio_visual_processor = processor
        job_id = self.upload()
        av = self.ready(job_id)['audio_visual']
        summary = av['bark_analysis']
        self.assertEqual(summary['status'], 'ready')
        self.assertEqual(summary['bark_count'], 1)
        self.assertEqual(summary['events'], [{'start_seconds': 0., 'end_seconds': .1, 'source_status': 'unknown', 'seek_seconds': None}])
        self.assertEqual(summary['audio_status'], 'present')
        self.assertEqual(summary['timestamp_reference'], 'selected_audio_start')
        self.assertFalse(summary['physical_alignment_verified'])
        self.assertEqual(self.client.get(f'/jobs/{job_id}').status_code, 401)
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)
        marker = json.loads((self.client.app.state.manager.jobs[job_id].directory / COMPLETION_NAME).read_text())
        self.assertEqual(marker['bark_analysis'], summary)
        self.assertNotIn('scores', summary)

    def test_generic_dog_event_count_is_not_mislabeled_as_bark_count(self):
        from backend.tests.test_av_bark_results import window
        def processor(source, config, cancel):
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            return metadata, events, [window('0', '1', dog=.99, growl=.99, howl=.99)]
        self.client.app.state.manager.audio_visual_processor = processor
        av = self.ready(self.upload())['audio_visual']
        self.assertEqual(av['event_count'], 1)
        self.assertEqual(av['bark_analysis']['bark_count'], 0)
        self.assertEqual(av['bark_analysis']['events'], [])

    def test_global_bark_proposals_are_not_assigned_or_duplicated_to_visible_dogs(self):
        from backend.tests.test_av_bark_results import window
        def processor(source, config, cancel):
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            return metadata, events, [window('0', '1', bark=.8)]
        self.client.app.state.manager.audio_visual_processor = processor
        for dog_ids in ([1], [1, 2]):
            with self.subTest(dog_ids=dog_ids):
                def visible_dogs(job, update):
                    render(job, update)
                    update(job, dog_statistics=[{'dog_id': dog_id, 'name': f'Dog #{dog_id}'} for dog_id in dog_ids])
                self.client.app.state.manager.renderer = visible_dogs
                job_id = self.upload()
                payload = self.ready(job_id)
                self.assertEqual([r['dog_id'] for r in payload['dog_statistics']], dog_ids)
                summary = payload['audio_visual']['bark_analysis']
                self.assertEqual(summary['bark_count'], 1)
                self.assertEqual(len(summary['events']), 1)
                self.assertEqual(summary['source_status'], 'unknown')
                self.assertTrue(all(row['source_status'] == 'unknown' and 'dog_id' not in row for row in summary['events']))
                self.assertTrue(all('bark_count' not in row and 'bark_events' not in row for row in payload['dog_statistics']))
                self.client.delete(f'/jobs/{job_id}', headers=self.headers)

    def test_processor_source_claims_do_not_become_per_dog_bark_results(self):
        from backend.tests.test_av_bark_results import window
        def processor(source, config, cancel):
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            # Injected source claims have no independently validated association.
            metadata['bark_analysis'] = {'source_status': 'assigned', 'dog_id': 1}
            events[0]['dog_id'] = 1
            raw = window('0', '1', bark=.8)
            raw.update(source_status='assigned', dog_id=1, source_evidence={'kind': 'unverified'})
            return metadata, events, [raw]
        self.client.app.state.manager.audio_visual_processor = processor
        job_id = self.upload()
        av = self.ready(job_id)['audio_visual']
        self.assertEqual(av['bark_analysis']['source_status'], 'unknown')
        self.assertEqual(av['bark_analysis']['events'], [{'start_seconds': 0., 'end_seconds': .1, 'source_status': 'unknown', 'seek_seconds': None}])
        exported = json.loads(self.client.get(av['exports']['jsonl'], headers=self.headers).content)
        self.assertNotIn('dog_id', exported)
        self.assertIsNone(exported['assigned_profile_id'])

    def test_malformed_bark_model_output_keeps_video_but_never_claims_zero(self):
        def processor(source, config, cancel):
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            return metadata, events, [{'start_seconds': '0', 'end_seconds': '1', 'scores': [.99]}]
        self.client.app.state.manager.audio_visual_processor = processor
        job_id = self.upload()
        av = self.ready(job_id)['audio_visual']
        self.assertEqual(av['status'], 'failed')
        self.assertNotIn('bark_analysis', av)
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)

    def test_multi_audio_playback_proof_failure_only_disables_seeking(self):
        import subprocess
        from backend.tests.test_av_bark_results import window
        source = self.root / 'synthetic-multi-audio.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:r=10:d=0.2',
                        '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=mono', '-t', '0.2',
                        '-map', '0:v:0', '-map', '1:a:0', '-map', '1:a:0', '-c:v', 'ffv1',
                        '-c:a', 'pcm_s16le', str(source)], check=True)
        def processor(source, config, cancel):
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            return metadata, events, [window('0', '1', bark=.8)]
        def failed_proof(source, directory, inspected, **kwargs):
            (directory / 'bark-playback.mp4').write_bytes(b'unverified partial must be removed')
            raise ValueError('private playback diagnostic must not appear')
        self.client.app.state.manager.audio_visual_processor = processor
        with patch('backend.audio_visual.playback.prepare_analysis_playback', side_effect=failed_proof) as prepare:
            job_id = self.upload(source.read_bytes())
            payload = self.ready(job_id)
        prepare.assert_called_once()
        bark = payload['audio_visual']['bark_analysis']
        self.assertEqual(bark['status'], 'ready')
        self.assertEqual(bark['bark_count'], 1)
        self.assertEqual(bark['seek_status'], 'unavailable')
        self.assertTrue(all(r['seek_seconds'] is None for r in bark['events']))
        self.assertNotIn('seek_path', bark)
        self.assertNotIn('private playback', json.dumps(payload))
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)
        directory = self.client.app.state.manager.jobs[job_id].directory
        self.assertFalse((directory / 'bark-playback.mp4').exists())
        self.assertEqual({p.name for p in directory.iterdir()}, {'result.mp4', COMPLETION_NAME, *EXPORT_NAMES.values()})

    def test_failed_audio_processor_preserves_video_and_sanitizes_errors(self):
        def fail(source, config, cancel):
            (source.parent / 'raw-private-scratch.bin').write_bytes(b'temporary')
            raise ValueError('private diagnostic must not appear')
        self.client.app.state.manager.audio_visual_processor = fail
        job_id = self.upload()
        metadata = self.ready(job_id)
        self.assertIsNone(metadata['error'])
        self.assertEqual(metadata['audio_visual']['status'], 'failed')
        self.assertEqual(metadata['audio_visual']['error'], FAILURE_MESSAGE)
        self.assertNotIn('private diagnostic', json.dumps(metadata))
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)
        self.assertEqual(self.client.get(f'/jobs/{job_id}/audio-visual/jsonl', headers=self.headers).status_code, 409)
        self.assertEqual([path.name for path in self.client.app.state.manager.jobs[job_id].directory.iterdir()], ['result.mp4'])

    def test_invalid_source_contracts_never_publish_events(self):
        def metadata_hash(metadata, events):
            metadata['source_sha256'] = '0' * 64
        def rate(metadata, events):
            metadata['pcm']['original_sample_rate'] = 16000
        def nonfinite(metadata, events):
            events[0]['event_score'] = float('nan')
        def bounds(metadata, events):
            events[0]['end_sample'] = 4801
        def duplicate(metadata, events):
            events.append(deepcopy(events[0]))
        def identity(metadata, events):
            events[0]['assigned_profile_id'] = 'unapproved-profile'
        def attribution(metadata, events):
            events[0]['attribution_status'] = 'assigned'
        def event_rate(metadata, events):
            events[0]['sample_rate'] = 16000
        def wrong_frames(metadata, events):
            events[0]['original_video_frame_indices'] = [0]
        for mutate in (metadata_hash, rate, nonfinite, bounds, duplicate, identity, attribution, event_rate, wrong_frames):
            with self.subTest(mutate=mutate.__name__):
                def processor(source, config, cancel):
                    metadata, events, windows = inferred_fixture(source, config, cancel)
                    mutate(metadata, events)
                    return metadata, events, windows
                self.client.app.state.manager.audio_visual_processor = processor
                job_id = self.upload()
                self.assertEqual(self.ready(job_id)['audio_visual']['status'], 'failed')
                directory = self.client.app.state.manager.jobs[job_id].directory
                self.assertEqual({path.name for path in directory.iterdir()}, {'result.mp4'})
                self.client.delete(f'/jobs/{job_id}', headers=self.headers)

    def test_processor_cannot_rebind_original_uploaded_source(self):
        def swapped(source, config, cancel):
            content = source.read_bytes()
            source.write_bytes(content[:-2] + b'\x01\x00')
            return inferred_fixture(source, config, cancel)
        self.client.app.state.manager.audio_visual_processor = swapped
        job_id = self.upload()
        self.assertEqual(self.ready(job_id)['audio_visual']['status'], 'failed')
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)

    def test_cancelled_processing_removes_source_video_and_sidecars(self):
        started = threading.Event()
        def wait_for_cancel(source, config, cancel):
            started.set()
            while not cancel.is_set():
                time.sleep(.01)
            raise Cancelled('cancelled')
        self.client.app.state.manager.audio_visual_processor = wait_for_cancel
        job_id = self.upload()
        self.assertTrue(started.wait(3))
        directory = self.settings.runtime / job_id
        self.assertEqual(self.client.delete(f'/jobs/{job_id}', headers=self.headers).status_code, 204)
        for _ in range(100):
            if job_id not in self.client.app.state.manager.jobs:
                break
            time.sleep(.01)
        self.assertNotIn(job_id, self.client.app.state.manager.jobs)
        self.assertFalse(directory.exists())

    def test_cooperative_audio_timeout_preserves_video(self):
        def wait_for_timeout(source, config, cancel):
            while not cancel.is_set():
                time.sleep(.005)
            raise Cancelled('cooperative AV timeout')
        manager = self.client.app.state.manager
        manager.settings = replace(manager.settings, process_timeout_seconds=.04)
        manager.audio_visual_processor = wait_for_timeout
        job_id = self.upload()
        self.assertEqual(self.ready(job_id)['audio_visual']['status'], 'failed')
        self.assertFalse(manager.jobs[job_id].cancel.is_set())
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)

    def test_exports_share_expiration_and_download_lease(self):
        job_id = self.upload()
        self.ready(job_id)
        manager = self.client.app.state.manager
        job = manager.jobs[job_id]
        endpoint = next(route.endpoint for route in self.client.app.routes if route.name == 'audio_visual_export')
        response = endpoint(Request({'type': 'http', 'app': self.client.app}), job_id, 'jsonl')
        self.assertEqual(job.readers, 1)
        job.expires_at = time.time() - 1
        manager.cleanup()
        self.assertTrue(job.directory.exists())
        self.assertEqual(self.client.get(f'/jobs/{job_id}/audio-visual/csv', headers=self.headers).status_code, 404)
        async def receive():
            return {'type': 'http.disconnect'}
        async def send(message):
            raise ConnectionError('synthetic disconnect')
        with self.assertRaises(ConnectionError):
            asyncio.run(response({'type': 'http', 'method': 'GET', 'headers': []}, receive, send))
        self.assertEqual(job.readers, 0)
        self.assertNotIn(job_id, manager.jobs)
        self.assertFalse(job.directory.exists())

    def test_export_allowlist_integrity_and_missing_file_rejection(self):
        job_id = self.upload()
        metadata = self.ready(job_id)
        job = self.client.app.state.manager.jobs[job_id]
        for suffix in ('raw-model-windows.json', 'input.video', '..%2finput.video', 'json', 'csv%2f..%2finput.video'):
            self.assertEqual(self.client.get(f'/jobs/{job_id}/audio-visual/{suffix}', headers=self.headers).status_code, 404)
        path = job.directory / EXPORT_NAMES['jsonl']
        original = path.read_bytes()
        path.write_bytes(original + b'corrupt')
        self.assertEqual(self.client.get(metadata['audio_visual']['exports']['jsonl'], headers=self.headers).status_code, 404)
        path.unlink()
        self.assertEqual(self.client.get(metadata['audio_visual']['exports']['jsonl'], headers=self.headers).status_code, 404)

    def test_export_symlink_rejection(self):
        job_id = self.upload()
        metadata = self.ready(job_id)
        job = self.client.app.state.manager.jobs[job_id]
        path = job.directory / EXPORT_NAMES['jsonl']
        original = path.read_bytes()
        path.unlink()
        outside = self.root / 'outside.jsonl'
        outside.write_bytes(original)
        try:
            path.symlink_to(outside)
        except NotImplementedError:
            self.skipTest('Symlinks unavailable on this host')
        except OSError as exc:
            if getattr(exc, 'winerror', None) == 1314:
                self.skipTest('Windows symlink privilege unavailable')
            raise
        self.assertEqual(self.client.get(metadata['audio_visual']['exports']['jsonl'], headers=self.headers).status_code, 404)
        self.client.delete(f'/jobs/{job_id}', headers=self.headers)
        self.assertEqual(outside.read_bytes(), original)

    def test_absent_audio_exports_an_empty_timeline(self):
        import subprocess
        video = self.root / 'silent-video.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:r=10:d=0.2',
                        '-c:v', 'ffv1', str(video)], check=True)
        job_id = self.upload(video.read_bytes())
        metadata = self.ready(job_id)
        self.assertEqual(metadata['audio_visual']['event_count'], 0)
        self.assertEqual(metadata['audio_visual']['bark_analysis']['status'], 'missing_audio')
        self.assertIsNone(metadata['audio_visual']['bark_analysis']['bark_count'])
        self.assertEqual(self.client.get(metadata['audio_visual']['exports']['jsonl'], headers=self.headers).content, b'')


def synthetic_media(path, *, seconds=2, rate=10, audio_rate=48000, audio=True):
    import subprocess
    command = ['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'color=s=16x16:r={rate}:d={seconds}']
    if audio:
        command += ['-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate={audio_rate}:duration={seconds}',
                    '-c:a', 'pcm_s16le']
    subprocess.run(command + ['-c:v', 'ffv1', str(path)], check=True)
    return path.read_bytes()


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class BarkGatedDetectionAPITests(unittest.TestCase):
    """Audio bark proposals select the only frames the visual worker analyzes."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        config = self.root / 'explicit-audio-config.json'
        config.write_text('{}')
        self.settings = Settings(token='a' * 48, runtime=self.root / 'jobs', weights=self.root / 'weights.pt',
            inference_python=Path('unused-python'), audio_visual_enabled=True, audio_visual_config=config,
            detection_scope='bark_intervals', bark_detection_padding_seconds=.5)
        self.gates, self.calls = [], []
        self.client = TestClient(create_app(self.settings, self.render, self.processor(('1/2', '1'))))
        self.client.__enter__()
        self.manager = self.client.app.state.manager
        self.headers = {'Authorization': 'Bearer ' + self.settings.token, 'Content-Type': 'application/octet-stream'}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.assertEqual(list(self.settings.runtime.iterdir()), [])
        self.temp.cleanup()

    def render(self, job, update):
        from backend.detection_gate import GATE_NAME, load_gate
        self.gates.append(load_gate(job.directory / GATE_NAME, source_sha256=job.source_sha256))
        render(job, update)

    def processor(self, *per_call):
        """Each argument is one call's (start, end) bark window, or None for no bark."""
        from backend.tests.test_av_bark_results import window
        def run(source, config, cancel):
            spans = per_call[min(len(self.calls), len(per_call) - 1)]
            self.calls.append(source.name)
            metadata, events, _ = inferred_fixture(source, config, cancel)
            metadata['config']['model'] = 'panns'
            # A scored negative window means no barks; absent model output is
            # unavailable and must never be presented as a verified zero.
            windows = [window(*spans, bark=.8)] if spans else [window('0', '2')]
            return metadata, events, windows
        return run

    def finish(self, content, expected='ready'):
        response = self.client.post('/jobs', content=content, headers=self.headers)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()['detection_scope'], 'bark_intervals')
        job_id = response.json()['id']
        for _ in range(300):
            result = self.client.get(f'/jobs/{job_id}', headers=self.headers)
            if result.json()['status'] in ('ready', 'failed') and not self.manager.jobs[job_id].running:
                self.assertEqual(result.json()['status'], expected, result.text)
                return job_id, result.json()
            time.sleep(.01)
        self.fail('Gated job did not complete')

    def test_detection_follows_bark_proposals_and_selects_only_bark_frames(self):
        job_id, payload = self.finish(synthetic_media(self.root / 'clip.mkv'))
        self.assertEqual(len(self.calls), 1)  # Matching disabled: proposals are published as-is.
        gate = self.gates[0]
        self.assertEqual((gate.status, gate.frame_count, gate.interval_count), ('ready', 20, 1))
        self.assertEqual(gate.display.ranges, ((5, 10),))   # 0.5-1.0 s at 10 fps
        self.assertEqual(gate.detect.ranges, ((0, 15),))    # +/-0.5 s detector padding
        bark = payload['audio_visual']['bark_analysis']
        self.assertEqual([(e['start_seconds'], e['end_seconds']) for e in bark['events']], [(.5, 1.)])
        self.assertEqual(payload['detection_scope'], 'bark_intervals')
        directory = self.manager.jobs[job_id].directory
        self.assertEqual({p.name for p in directory.iterdir()}, {'result.mp4', COMPLETION_NAME, *EXPORT_NAMES.values()})

    def test_job_reports_validation_while_listening_before_any_detection(self):
        started, release = threading.Event(), threading.Event()
        proposals = self.processor(('1/2', '1'))
        def delayed(source, config, cancel):
            started.set()
            while not release.wait(.01):
                if cancel.is_set():
                    raise Cancelled('cancelled')
            return proposals(source, config, cancel)
        self.manager.audio_visual_processor = delayed
        response = self.client.post('/jobs', content=synthetic_media(self.root / 'clip.mkv'), headers=self.headers)
        job_id = response.json()['id']
        self.assertTrue(started.wait(3))
        metadata = self.client.get(f'/jobs/{job_id}', headers=self.headers).json()
        self.assertEqual((metadata['status'], metadata['audio_visual']['status']), ('validating', 'processing'))
        self.assertEqual(self.gates, [])
        release.set()
        for _ in range(300):
            if self.client.get(f'/jobs/{job_id}', headers=self.headers).json()['status'] == 'ready' \
                    and not self.manager.jobs[job_id].running:
                break
            time.sleep(.01)
        self.assertEqual(len(self.gates), 1)

    def test_failed_proposals_render_the_video_without_any_detection(self):
        def fail(source, config, cancel):
            self.calls.append(source.name)
            raise ValueError('private diagnostic must not appear')
        self.manager.audio_visual_processor = fail
        job_id, payload = self.finish(synthetic_media(self.root / 'clip.mkv'))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((self.gates[0].status, self.gates[0].detect.ranges), ('unavailable', ()))
        self.assertEqual(payload['audio_visual']['status'], 'failed')
        self.assertNotIn('private diagnostic', json.dumps(payload))
        self.assertEqual(self.client.get(f'/jobs/{job_id}/video', headers=self.headers).content, VIDEO)

    def test_missing_audio_selects_no_frames(self):
        _, payload = self.finish(synthetic_media(self.root / 'silent.mkv', audio=False))
        self.assertEqual((self.gates[0].status, self.gates[0].detect.ranges), ('missing_audio', ()))
        self.assertEqual(payload['audio_visual']['bark_analysis']['status'], 'missing_audio')

    def test_no_bark_proposals_select_no_frames(self):
        self.manager.settings = replace(self.manager.settings, bark_attribution_enabled=True)
        self.manager.audio_visual_processor = self.processor(None)
        _, payload = self.finish(synthetic_media(self.root / 'clip.mkv'))
        self.assertEqual((self.gates[0].status, self.gates[0].detect.ranges), ('no_barks', ()))
        self.assertEqual(payload['audio_visual']['bark_analysis']['bark_count'], 0)
        self.assertEqual(len(self.calls), 1)

    def test_missing_model_output_is_unavailable_not_zero_barks(self):
        proposals = self.processor(None)
        def missing(source, config, cancel):
            metadata, events, _ = proposals(source, config, cancel)
            return metadata, events, []
        self.manager.audio_visual_processor = missing
        _, payload = self.finish(synthetic_media(self.root / 'clip.mkv'))
        self.assertEqual((self.gates[0].status, self.gates[0].detect.ranges), ('unavailable', ()))
        self.assertIsNone(payload['audio_visual']['bark_analysis']['bark_count'])

    def test_matching_phase_never_republishes_different_bark_proposals(self):
        self.manager.settings = replace(self.manager.settings, bark_attribution_enabled=True)
        for second, expected_calls in ((('1/2', '1'), 2), (('3/2', '2'), 2)):
            with self.subTest(second=second):
                self.calls.clear()
                self.manager.audio_visual_processor = self.processor(('1/2', '1'), second)
                job_id, payload = self.finish(synthetic_media(self.root / f'clip-{second[0][0]}.mkv'))
                self.assertEqual(len(self.calls), expected_calls)
                bark = payload['audio_visual']['bark_analysis']
                # The boxes were gated on 0.5-1.0 s, so that is what gets published.
                self.assertEqual([(e['start_seconds'], e['end_seconds']) for e in bark['events']], [(.5, 1.)])
                self.assertEqual(bark['matching_status'], 'unavailable')
                self.client.delete(f'/jobs/{job_id}', headers=self.headers)

    def test_matching_failure_keeps_phase_one_bark_times(self):
        self.manager.settings = replace(self.manager.settings, bark_attribution_enabled=True)
        proposals = self.processor(('1/2', '1'))
        def second_call_fails(source, config, cancel):
            if self.calls:
                self.calls.append('matching')
                raise RuntimeError('matching crashed')
            return proposals(source, config, cancel)
        self.manager.audio_visual_processor = second_call_fails
        _, payload = self.finish(synthetic_media(self.root / 'clip.mkv'))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(payload['audio_visual']['status'], 'ready')
        self.assertEqual(payload['audio_visual']['bark_analysis']['bark_count'], 1)

    def test_clips_longer_than_matching_limit_skip_the_second_audio_pass(self):
        self.manager.settings = replace(self.manager.settings, bark_attribution_enabled=True)
        _, payload = self.finish(synthetic_media(self.root / 'long.mkv', seconds=31, rate=2, audio_rate=8000))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(payload['audio_visual']['bark_analysis']['bark_count'], 1)

    def test_cancel_while_listening_never_starts_detection(self):
        started = threading.Event()
        def wait_for_cancel(source, config, cancel):
            started.set()
            while not cancel.is_set():
                time.sleep(.01)
            raise Cancelled('cancelled')
        self.manager.audio_visual_processor = wait_for_cancel
        response = self.client.post('/jobs', content=synthetic_media(self.root / 'clip.mkv'), headers=self.headers)
        job_id = response.json()['id']
        self.assertTrue(started.wait(3))
        self.assertEqual(self.client.delete(f'/jobs/{job_id}', headers=self.headers).status_code, 204)
        for _ in range(200):
            if job_id not in self.manager.jobs:
                break
            time.sleep(.01)
        self.assertNotIn(job_id, self.manager.jobs)
        self.assertEqual(self.gates, [])


class DisabledAndSettingsTests(unittest.TestCase):
    def test_disabled_payload_and_cleanup_match_existing_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(token='f' * 48, runtime=root / 'jobs', weights=root / 'weights', inference_python=Path('unused'))
            def forbidden_processor(*args):
                raise AssertionError('Disabled feature must not invoke inference')
            with TestClient(create_app(settings, render, forbidden_processor)) as client:
                headers = {'Authorization': 'Bearer ' + settings.token, 'Content-Type': 'application/octet-stream'}
                response = client.post('/jobs', content=b'original input bytes', headers=headers)
                job_id = response.json()['id']
                manager = client.app.state.manager
                for _ in range(100):
                    metadata = client.get(f'/jobs/{job_id}', headers=headers).json()
                    if metadata['status'] == 'ready' and not manager.jobs[job_id].running:
                        break
                    time.sleep(.01)
                expected_keys = set(Job('id', root).payload())
                self.assertNotIn('audio_visual', expected_keys)
                self.assertEqual(set(metadata), expected_keys)
                self.assertEqual(client.get(f'/jobs/{job_id}/video', headers=headers).content, VIDEO)
                self.assertEqual(client.get(f'/jobs/{job_id}/audio-visual/jsonl', headers=headers).status_code, 404)
                self.assertEqual({path.name for path in manager.jobs[job_id].directory.iterdir()}, {'result.mp4'})
                self.assertIsNone(manager.jobs[job_id].source_sha256)

    def test_bark_interval_detection_is_strict_opt_in(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = Settings(token='x' * 48, runtime=root / 'jobs', weights=root / 'weights', inference_python=Path('unused'))
            self.assertEqual(base.detection_scope, 'full_clip')
            with self.assertRaisesRegex(ValueError, 'requires opt-in audio-visual'):
                replace(base, detection_scope='bark_intervals')
            enabled = replace(base, audio_visual_enabled=True, audio_visual_config=root / 'audio.json')
            self.assertEqual(replace(enabled, detection_scope='bark_intervals').detection_scope, 'bark_intervals')
            for change in ({'detection_scope': 'everything'}, {'bark_detection_padding_seconds': .4},
                           {'bark_detection_padding_seconds': float('nan')}, {'bark_detection_padding_seconds': True},
                           {'bark_track_presence_seconds': 3.5}, {'bark_track_presence_seconds': -1}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    replace(enabled, **{'detection_scope': 'bark_intervals', **change})
            path = root / 'server-sandbox.json'
            config = {'token': 'x' * 48, 'device': 'cuda:0', 'weights': 'unused.pt', 'inference_python': 'unused-python',
                      'breed_weights': 'unused-breed.pt', 'audio_visual_enabled': True,
                      'audio_visual_config': str(root / 'audio.json'), 'detection_scope': 'bark_intervals',
                      'bark_detection_padding_seconds': 1.5}
            with patch.dict(os.environ, {'BARK_CONFIG': str(path), 'BARK_API_TOKEN': 'x' * 48}):
                path.write_text(json.dumps(config))
                loaded = Settings.load()
                self.assertEqual((loaded.detection_scope, loaded.bark_detection_padding_seconds), ('bark_intervals', 1.5))
                for value in (True, ['bark_intervals'], 'bark'):
                    with self.subTest(value=value):
                        path.write_text(json.dumps({**config, 'detection_scope': value}))
                        with self.assertRaises(ValueError):
                            Settings.load()
                path.write_text(json.dumps({**config, 'audio_visual_enabled': False}))
                with self.assertRaises(ValueError):
                    Settings.load()

    def test_settings_are_strict_and_never_enable_without_explicit_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = Settings(token='x' * 48, runtime=root / 'jobs', weights=root / 'weights', inference_python=Path('unused'))
            for value in ('false', 0, 1, None):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    replace(base, audio_visual_enabled=value)
            with self.assertRaises(ValueError):
                replace(base, audio_visual_enabled=True)
            with self.assertRaises(ValueError):
                replace(base, audio_visual_config='string-instead-of-Path')
            path = root / 'server-sandbox.json'
            config = {'token': 'x' * 48, 'device': 'cuda:0', 'weights': 'unused.pt',
                      'inference_python': 'unused-python', 'breed_weights': 'unused-breed.pt'}
            with patch.dict(os.environ, {'BARK_CONFIG': str(path), 'BARK_API_TOKEN': 'x' * 48}):
                path.write_text(json.dumps(config))
                self.assertFalse(Settings.load().audio_visual_enabled)
                config.update(audio_visual_enabled='false')
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    Settings.load()
                config.update(audio_visual_enabled=True, audio_visual_config=str(root / 'approved-audio.json'))
                path.write_text(json.dumps(config))
                self.assertEqual(Settings.load().audio_visual_config, root / 'approved-audio.json')


if __name__ == '__main__':
    unittest.main()
