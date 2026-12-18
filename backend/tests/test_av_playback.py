"""Synthetic multi-track playback proofs and authenticated lifecycle checks.

No owner benchmark, animal labels, real detector or model inference is used.
"""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.requests import Request

from backend.app import create_app
from backend.audio_visual.application import COMPLETION_NAME, EXPORT_NAMES
from backend.audio_visual.media import inspect_media, run_tool
from backend.audio_visual.playback import PLAYBACK_NAME, approved_analysis_playback, prepare_analysis_playback
from backend.settings import Settings


def multi_audio_fixture(path, count=12):
    """First440Hz track differs from the default880Hz track; never a bark label."""
    mapping = ['-map', '0:v:0', '-map', '1:a:0']
    mapping += [v for _ in range(count-1) for v in ('-map', '2:a:0')]
    disposition = [v for i in range(count) for v in (f'-disposition:a:{i}', 'default' if i == count-1 else '0')]
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=32x32:r=10:d=1',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=1',
        '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=48000:duration=1',
        *mapping, '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
        *disposition, '-metadata', 'title=synthetic-global-title',
        '-metadata', 'comment=synthetic-private-comment', '-metadata:s:a:0', 'title=synthetic-track-title',
        '-t', '1', str(path)], check=True)


def pcm_digest(path, index):
    return run_tool(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', f'0:{index}',
                     '-vn', '-c:a', 'pcm_f32le', '-f', 'hash', '-hash', 'sha256', '-'], max_bytes=4096)


def declared_processor(source, config, cancel):
    from backend.tests.test_av_bark_results import window
    inspected = inspect_media(source, cancel=cancel)
    inspected.update(recording_id='rec_'+inspected['source_sha256'][:24], calibration_status='uncalibrated',
                     config={'model': 'panns', 'audio_to_video_offset_seconds': None})
    audio = inspected['audio']
    inspected['pcm'] = {'original_sample_rate': audio['sample_rate'], 'original_channels': audio['channels'],
                        'original_sample_frames': audio['decoded_sample_frames']}
    # Artificial score vector tests plumbing; the sine wave is not ground truth.
    return inspected, [], [window('0', '1/2', bark=.8)]


def passthrough_renderer(job, update):
    update(job, status='rendering')
    shutil.copyfile(job.directory/'input.video', job.directory/'result.mp4')


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class AnalysisPlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.media_temp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.media_temp.name)/'synthetic.mp4'
        multi_audio_fixture(cls.source)
        cls.inspected = inspect_media(cls.source)

    @classmethod
    def tearDownClass(cls):
        cls.media_temp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_selected_audio_only_exact_clocks_pcm_and_stripped_metadata(self):
        info = prepare_analysis_playback(self.source, self.directory, self.inspected, max_source_bytes=1024*1024)
        output = self.directory/PLAYBACK_NAME
        after = inspect_media(output)
        self.assertEqual(after['audio_stream_count'], 1)
        self.assertEqual(after['video_pts'], self.inspected['video_pts'])
        self.assertEqual(after['audio']['decoded_sample_frames'], self.inspected['audio']['decoded_sample_frames'])
        self.assertEqual(pcm_digest(output, 1), pcm_digest(self.source, 1))
        self.assertNotEqual(pcm_digest(output, 1), pcm_digest(self.source, 12))
        self.assertTrue(info['video_pts_preserved']); self.assertTrue(info['single_audio_stream_verified'])
        self.assertEqual(info['sha256'], hashlib.sha256(output.read_bytes()).hexdigest())
        tags = json.loads(run_tool(['ffprobe', '-v', 'error', '-show_entries', 'format_tags:stream_tags', '-of', 'json', str(output)]))
        self.assertNotIn('title', tags.get('format', {}).get('tags', {}))
        self.assertNotIn('comment', tags.get('format', {}).get('tags', {}))
        self.assertTrue(all('title' not in stream.get('tags', {}) for stream in tags['streams']))
        self.assertEqual({p.name for p in self.directory.iterdir()}, {PLAYBACK_NAME})

    def test_source_binding_zero_origin_and_cancellation_fail_without_partial(self):
        bad = deepcopy(self.inspected); bad['source_sha256'] = '0'*64
        with self.assertRaises(ValueError):prepare_analysis_playback(self.source, self.directory, bad, max_source_bytes=1024*1024)
        bad = deepcopy(self.inspected); bad['video_pts'][0]['pts'] = 1
        with self.assertRaises(ValueError):prepare_analysis_playback(self.source, self.directory, bad, max_source_bytes=1024*1024)
        import threading
        from backend.audio_visual.media import Cancelled
        cancel=threading.Event();cancel.set()
        with self.assertRaises(Cancelled):prepare_analysis_playback(self.source,self.directory,self.inspected,cancel=cancel,max_source_bytes=1024*1024)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_changed_remux_video_clock_is_rejected_without_partial(self):
        from backend.audio_visual import playback
        original = playback.inspect_media
        def changed(*args, **kwargs):
            data = original(*args, **kwargs)
            data['video_pts'][1]['pts'] += 1
            return data
        with patch.object(playback, 'inspect_media', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'clocks'):
                prepare_analysis_playback(self.source,self.directory,self.inspected,max_source_bytes=1024*1024)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_changed_pcm_checksum_is_rejected_without_partial(self):
        from backend.audio_visual import playback
        original, calls = playback.run_tool, []
        def changed(command, **kwargs):
            if '-hash' in command:
                calls.append(command)
                return b'SHA256='+ (b'a' if len(calls)==1 else b'b')*64+b'\n'
            return original(command, **kwargs)
        with patch.object(playback, 'run_tool', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'PCM'):
                prepare_analysis_playback(self.source,self.directory,self.inspected,max_source_bytes=1024*1024)
        self.assertEqual(len(calls), 2)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_stream_copy_failure_removes_partial_sidecar(self):
        # FFV1/PCM muxing support varies by FFmpeg version. Exercise an actual
        # partial-write failure without assuming that codec pair is unsupported.
        original=hashlib.sha256(self.source.read_bytes()).hexdigest()
        from backend.audio_visual.media import MediaError
        def fail_mux(command, **kwargs):
            self.assertIn('-c', command)
            self.assertIn('copy', command)
            Path(command[-1]).write_bytes(b'partial mux output')
            raise MediaError('Synthetic stream-copy failure')
        with patch('backend.audio_visual.playback.run_tool', side_effect=fail_mux) as run:
            with self.assertRaisesRegex(MediaError, 'stream-copy failure'):
                prepare_analysis_playback(self.source,self.directory,self.inspected,max_source_bytes=1024*1024)
        run.assert_called_once()
        self.assertEqual(list(self.directory.iterdir()),[])
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(),original)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class AnalysisPlaybackAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.media_temp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.media_temp.name)/'synthetic.mp4'; multi_audio_fixture(cls.source)

    @classmethod
    def tearDownClass(cls):cls.media_temp.cleanup()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        config=self.root/'fixture-audio.json';config.write_text('{}')
        self.settings=Settings(token='a'*48,runtime=self.root/'jobs',weights=self.root/'unused.pt',
            inference_python=self.root/'unused-python',audio_visual_enabled=True,audio_visual_config=config)
        self.client=TestClient(create_app(self.settings,passthrough_renderer,declared_processor));self.client.__enter__()
        self.headers={'Authorization':'Bearer '+self.settings.token,'Content-Type':'application/octet-stream'}

    def tearDown(self):
        self.client.__exit__(None,None,None);self.assertEqual(list(self.settings.runtime.iterdir()),[]);self.temp.cleanup()

    def ready(self,content=None):
        response=self.client.post('/jobs',content=self.source.read_bytes() if content is None else content,headers=self.headers)
        self.assertEqual(response.status_code,202,response.text);identifier=response.json()['id']
        for _ in range(500):
            response=self.client.get(f'/jobs/{identifier}',headers=self.headers)
            value=response.json()
            if value['status'] in ('ready','failed') and not self.client.app.state.manager.jobs[identifier].running:
                self.assertEqual(value['status'],'ready',value);return identifier,value
            time.sleep(.01)
        self.fail('Synthetic playback job did not complete')

    def test_auth_ranges_selected_track_and_delete_cleanup(self):
        identifier,payload=self.ready();bark=payload['audio_visual']['bark_analysis']
        self.assertEqual(bark['status'],'ready');self.assertEqual(bark['seek_target'],'analysis_playback')
        self.assertEqual(bark['seek_status'],'available');self.assertEqual(bark['events'][0]['seek_seconds'],0)
        url=bark['seek_path'];self.assertEqual(url,f'/jobs/{identifier}/bark-playback')
        self.assertEqual(self.client.get(url).status_code,401)
        self.assertEqual(self.client.get(url,headers={'Authorization':'Bearer wrong'}).status_code,401)
        job=self.client.app.state.manager.jobs[identifier];path=job.directory/PLAYBACK_NAME
        self.assertEqual(self.client.get(url,headers=self.headers).content,path.read_bytes())
        response=self.client.get(url,headers={**self.headers,'Range':'bytes=0-15'})
        self.assertEqual(response.status_code,206);self.assertEqual(response.content,path.read_bytes()[:16])
        self.assertEqual(job.readers,0)
        self.assertEqual({p.name for p in job.directory.iterdir()},{'result.mp4',COMPLETION_NAME,*EXPORT_NAMES.values(),PLAYBACK_NAME})
        self.assertEqual(inspect_media(path)['audio_stream_count'],1)
        self.assertEqual(pcm_digest(path,1),pcm_digest(self.source,1))
        self.assertNotEqual(pcm_digest(path,1),pcm_digest(self.source,12))
        self.client.delete(f'/jobs/{identifier}',headers=self.headers)
        self.assertFalse(job.directory.exists());self.assertEqual(self.client.get(url,headers=self.headers).status_code,404)

    def test_integrity_allowlist_and_symlink_fail_without_losing_processed_video(self):
        identifier,payload=self.ready();job=self.client.app.state.manager.jobs[identifier];url=payload['audio_visual']['bark_analysis']['seek_path']
        path=job.directory/PLAYBACK_NAME;original=path.read_bytes();path.write_bytes(original+b'corrupt')
        self.assertEqual(self.client.get(url,headers=self.headers).status_code,404);self.assertEqual(job.readers,0)
        self.assertEqual(self.client.get(f'/jobs/{identifier}/video',headers=self.headers).status_code,200)
        path.write_bytes(original);marker=job.directory/COMPLETION_NAME;data=json.loads(marker.read_text())
        data['analysis_playback']['file_name']='../outside.mp4';marker.write_text(json.dumps(data))
        self.assertEqual(self.client.get(url,headers=self.headers).status_code,404)
        data['analysis_playback']['file_name']=PLAYBACK_NAME;marker.write_text(json.dumps(data))
        outside=self.root/'outside.mp4';outside.write_bytes(original);path.unlink()
        try:path.symlink_to(outside)
        except (OSError,NotImplementedError):return
        self.assertEqual(self.client.get(url,headers=self.headers).status_code,404)
        self.client.delete(f'/jobs/{identifier}',headers=self.headers);self.assertEqual(outside.read_bytes(),original)

    def test_single_audio_keeps_original_seek_without_a_sidecar(self):
        source=self.root/'single.mp4';multi_audio_fixture(source,count=1)
        from backend.audio_visual import playback
        with patch.object(playback,'prepare_analysis_playback') as prepare:
            identifier,payload=self.ready(source.read_bytes())
        prepare.assert_not_called()
        bark=payload['audio_visual']['bark_analysis']
        self.assertEqual(bark['seek_target'],'original_video');self.assertEqual(bark['seek_status'],'available')
        self.assertNotIn('seek_path',bark)
        job=self.client.app.state.manager.jobs[identifier]
        self.assertFalse((job.directory/PLAYBACK_NAME).exists())
        self.assertEqual(self.client.get(f'/jobs/{identifier}/bark-playback',headers=self.headers).status_code,404)
        self.assertEqual(job.readers,0)

    def test_expiration_and_disconnect_release_same_job_lease(self):
        identifier,_=self.ready();manager=self.client.app.state.manager;job=manager.jobs[identifier]
        endpoint=next(route.endpoint for route in self.client.app.routes if route.name=='bark_playback')
        response=endpoint(Request({'type':'http','app':self.client.app}),identifier);self.assertEqual(job.readers,1)
        job.expires_at=time.time()-1;manager.cleanup();self.assertTrue(job.directory.exists())
        self.assertEqual(self.client.get(f'/jobs/{identifier}/bark-playback',headers=self.headers).status_code,404)
        async def receive():return {'type':'http.disconnect'}
        async def send(message):raise ConnectionError('synthetic disconnect')
        with self.assertRaises(ConnectionError):asyncio.run(response({'type':'http','method':'GET','headers':[]},receive,send))
        self.assertEqual(job.readers,0);self.assertFalse(job.directory.exists());self.assertNotIn(identifier,manager.jobs)


if __name__=='__main__':unittest.main()
