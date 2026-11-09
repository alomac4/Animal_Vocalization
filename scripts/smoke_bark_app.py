"""Exercise authenticated upload -> isolated real audio -> app result contract.

The visual renderer is a declared passthrough fixture, not GPU/dog-renderer or
phone/Tailscale validation. Requires existing local audio weights and environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNTIME_SOURCES = ('backend/app.py', 'backend/jobs.py', 'backend/settings.py',
    'backend/audio_visual/application.py', 'backend/audio_visual/bark_results.py',
    'backend/audio_visual/pipeline.py', 'backend/audio_visual/media.py',
    'backend/audio_visual/worker.py', 'backend/audio_visual/worker_runtime.py',
    'backend/audio_visual/playback.py')


def smoke(args):
    from fastapi.testclient import TestClient
    from backend.app import create_app
    from backend.audio_visual.media import inspect_media
    from backend.settings import Settings

    if args.output.exists():
        raise ValueError('Output directory must be new')
    snapshot = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in RUNTIME_SOURCES}
    if args.source.is_symlink() or not args.source.is_file() or args.source.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('Expected local video at most32MiB')
    inspected = inspect_media(args.source)
    frames = inspected['video_pts']
    if not frames or inspected['audio'] is None:
        raise ValueError('Smoke requires real video and audio')
    from backend.audio_visual.contracts import VideoFrame
    clocks = [VideoFrame(**r) for r in frames]
    duration = clocks[-1].start + clocks[-1].duration - clocks[0].start
    if not 0 < duration <= 20:
        raise ValueError('Smoke requires at most20seconds')
    # This never reads or writes the owner's server config or credentials.
    token = secrets.token_urlsafe(48)
    with tempfile.TemporaryDirectory(prefix='bark-app-smoke-') as temporary:
        settings = Settings(token=token, runtime=Path(temporary) / 'jobs',
            weights=ROOT / 'backend/assets/dog-openimages-aug-best.pt',
            inference_python=Path(sys.executable).absolute(), audio_visual_enabled=True,
            audio_visual_config=args.audio_config.absolute(),
            audio_visual_python=args.audio_python.absolute(), process_timeout_seconds=120,
            max_upload_bytes=32 * 1024 * 1024, max_duration_seconds=20,
            model_label='Smoke passthrough visual fixture; real isolated bark model')

        def passthrough(job, update):
            update(job, status='rendering', progress=None)
            shutil.copyfile(job.directory / 'input.video', job.directory / 'result.mp4')

        started = time.perf_counter()
        with TestClient(create_app(settings, renderer=passthrough)) as client:
            assert client.get('/health').status_code == 401
            headers = {'Authorization': 'Bearer ' + token}
            health = client.get('/health', headers=headers)
            assert health.status_code == 200
            response = client.post('/jobs', headers={**headers, 'Content-Type': 'application/octet-stream'},
                                   content=args.source.read_bytes())
            if response.status_code != 202:
                raise ValueError('Upload not accepted')
            job_id = response.json()['id']
            deadline = time.monotonic() + 150
            states = []
            while True:
                response = client.get('/jobs/' + job_id, headers=headers)
                if response.status_code != 200:
                    raise ValueError('Job polling failed')
                job = response.json()
                if not states or states[-1] != job['status']:
                    states.append(job['status'])
                if job['status'] in ('ready', 'failed'):
                    break
                if time.monotonic() > deadline:
                    raise ValueError('Smoke job deadline exceeded')
                threading.Event().wait(.05)
            if job['status'] != 'ready' or job.get('audio_visual', {}).get('status') != 'ready':
                raise ValueError('Real audio stage did not complete')
            bark = job['audio_visual']['bark_analysis']
            if bark['status'] != 'ready' or bark['source_status'] != 'unknown':
                raise ValueError('Expected bounded unassigned real bark proposals')
            exports = {}
            for kind, route in job['audio_visual']['exports'].items():
                downloaded = client.get(route, headers=headers)
                assert downloaded.status_code == 200
                exports[kind] = {'bytes': len(downloaded.content),
                                 'sha256': hashlib.sha256(downloaded.content).hexdigest()}
                assert client.get(route).status_code == 401
            playback_verified = None
            if bark.get('seek_target') == 'analysis_playback' and bark.get('seek_status') == 'available':
                route = '/jobs/' + job_id + '/bark-playback'
                assert bark.get('seek_path') == route
                assert client.get(route).status_code == 401
                preview = client.get(route, headers=headers)
                assert preview.status_code == 200
                partial = client.get(route, headers={**headers, 'Range': 'bytes=0-31'})
                assert partial.status_code == 206 and partial.content == preview.content[:32]
                downloaded = Path(temporary) / 'downloaded-analysis-playback.mp4'
                downloaded.write_bytes(preview.content)
                playable = inspect_media(downloaded)
                from backend.audio_visual.playback import _video_clock, _audio_clock
                assert playable['audio_stream_count'] == 1
                assert _video_clock(playable['video_pts']) == _video_clock(inspected['video_pts'])
                assert _audio_clock(playable['audio']) == _audio_clock(inspected['audio'])
                from backend.audio_visual.media import run_tool
                def pcm_checksum(path, index):
                    return run_tool(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path),
                        '-map', f'0:{index}', '-vn', '-c:a', 'pcm_f32le', '-f', 'hash', '-hash', 'sha256', '-'], max_bytes=4096)
                assert pcm_checksum(downloaded, playable['audio']['stream_index']) == pcm_checksum(args.source, inspected['audio']['stream_index'])
                playback_verified = {'authenticated_download': True, 'range_response_verified': True,
                    'single_analyzed_audio_pcm_verified': True, 'original_video_pts_verified': True,
                    'sha256': hashlib.sha256(preview.content).hexdigest(), 'bytes': len(preview.content)}
            result = client.get('/jobs/' + job_id + '/video', headers=headers)
            assert result.status_code == 200
            assert hashlib.sha256(result.content).hexdigest() == inspected['source_sha256']
            assert client.delete('/jobs/' + job_id, headers=headers).status_code in (200, 202, 204)
            assert client.get('/jobs/' + job_id, headers=headers).status_code == 404
            assert not (settings.runtime / job_id).exists()
        assert not any(settings.runtime.iterdir())
    if snapshot != {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in RUNTIME_SOURCES}:
        raise ValueError('Runtime implementation changed during smoke')
    args.output.mkdir(parents=True)
    # Public job payload contains no bearer credential or private worker features.
    (args.output / 'app-job.json').write_text(json.dumps(job, indent=2) + '\n')
    report = {'source_sha256': inspected['source_sha256'], 'input_duration_seconds': str(duration),
        'audio_model_config_sha256': hashlib.sha256(args.audio_config.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_sha256': snapshot, 'source_snapshots_verified_unchanged': True,
        'wall_seconds_including_upload_and_audio_worker': time.perf_counter() - started,
        'job_states_observed': states, 'bark_analysis': bark, 'exports': exports,
        'analysis_playback_verification': playback_verified,
        'authentication_rejection_verified': True, 'deletion_and_retention_cleanup_verified': True,
        'real_pretrained_audio_executed': True, 'isolated_audio_worker_requested': True,
        'visual_renderer': 'passthrough_fixture_not_detector_validation',
        'phone_tailscale_gpu_validated': False}
    (args.output / 'smoke-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'bark_analysis': bark,
                      'wall_seconds': report['wall_seconds_including_upload_and_audio_worker']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--audio-config', type=Path, required=True)
    parser.add_argument('--audio-python', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        smoke(args)
    except (OSError, KeyError, ValueError, AssertionError) as exc:
        parser.exit(2, f'Bark app smoke failed ({type(exc).__name__}); no completed report accepted.\n')


if __name__ == '__main__':
    main()
