import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from unittest.mock import patch

from backend.audio_visual.media import Cancelled, MediaError, inspect_media, run_tool, decode_audio


class ProcessTests(unittest.TestCase):
    def test_modern_ffprobe_frame_duration_retains_explicit_clock(self):
        from backend.audio_visual import media
        payloads = self.selected_probe_payloads()
        payloads[1] = json.dumps({'frames': [
            {'stream_index': 0, 'pts': 0, 'duration': 1}
        ]}).encode()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'explicit-modern-duration-fixture'
            source.write_bytes(b'synthetic modern ffprobe duration fixture')
            with patch.object(media, 'run_tool', side_effect=payloads):
                actual = inspect_media(source)
        self.assertEqual(actual['video_frame_count'], 1)
        self.assertEqual(str(actual['video_pts'][0]['duration']), '1')

    def test_container_origin_is_explicit_finite_and_not_guessed(self):
        from backend.audio_visual import media
        for declared, expected in [('0.000000', '0'), ('2.5', '5/2'), ('N/A', None),
                                   (None, None), (float('nan'), None), (False, None)]:
            with self.subTest(declared=declared), tempfile.TemporaryDirectory() as folder:
                payloads = self.selected_probe_payloads()
                inventory = json.loads(payloads[0])
                inventory['format'] = {'start_time': declared}
                payloads[0] = json.dumps(inventory).encode()
                source = Path(folder) / 'synthetic-probe-fixture'
                source.write_bytes(b'declared source clock fixture')
                with patch.object(media, 'run_tool', side_effect=payloads) as runner:
                    actual = inspect_media(source)
                self.assertEqual(actual['container_start_seconds'], expected)
                self.assertEqual(actual['audio_stream_count'], 1)
                self.assertEqual(actual['video_stream_index'], 0)
                command = runner.call_args_list[0].args[0]
                self.assertIn('-show_format', command)
                self.assertIn('format=start_time', command[command.index('-show_entries') + 1])
                self.assertEqual(runner.call_count, 3)

    @staticmethod
    def selected_probe_payloads():
        return [json.dumps(value).encode() for value in (
            {'streams': [{'index': 0, 'codec_type': 'video', 'time_base': '1', 'start_pts': 0},
                         {'index': 1, 'codec_type': 'audio', 'sample_rate': '1', 'channels': 1,
                          'time_base': '1', 'start_pts': 0}]},
            {'frames': [{'stream_index': 0, 'pts': 0, 'pkt_duration': 1}]},
            {'frames': [{'stream_index': 1, 'pts': 0, 'nb_samples': 1}]})]

    def test_selected_probes_share_original_output_budget(self):
        from backend.audio_visual import media
        payloads = self.selected_probe_payloads()
        budget, limits = sum(map(len, payloads)) - 1, []

        def bounded_fixture(command, **kwargs):
            value = payloads[len(limits)]
            limits.append(kwargs['max_bytes'])
            if len(value) > kwargs['max_bytes']:
                raise MediaError('Media tool output exceeds budget')
            return value

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'declared-clock-fixture'; source.write_bytes(b'synthetic probe fixture')
            with patch.object(media, 'MAX_PROBE_BYTES', budget), patch.object(media, 'run_tool', side_effect=bounded_fixture):
                with self.assertRaisesRegex(MediaError, 'exceeds budget'):
                    inspect_media(source)
        self.assertEqual(limits, [budget, budget-len(payloads[0]), len(payloads[2])-1])

    def test_selected_probes_share_original_deadline(self):
        from backend.audio_visual import media
        payloads = self.selected_probe_payloads()
        state, limits = {'seconds': 0}, []

        def timed_fixture(command, **kwargs):
            value = payloads[len(limits)]
            limits.append(kwargs['timeout'])
            if kwargs['timeout'] < 4:
                raise MediaError('Media processing timed out')
            state['seconds'] += 4
            return value

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'declared-clock-fixture'; source.write_bytes(b'synthetic probe fixture')
            with patch.object(media.time, 'monotonic', side_effect=lambda: state['seconds']), patch.object(media, 'run_tool', side_effect=timed_fixture):
                with self.assertRaisesRegex(MediaError, 'timed out'):
                    inspect_media(source, timeout=10)
        self.assertEqual(limits, [10, 6, 2])

    def test_timeout_and_budget(self):
        with self.assertRaises(MediaError):
            run_tool([sys.executable, '-c', 'import time; time.sleep(5)'], timeout=.05)
        with self.assertRaises(MediaError):
            run_tool([sys.executable, '-c', 'print("x" * 10000)'], max_bytes=100)

    def test_cancellation_during_process(self):
        cancel = threading.Event()
        timer = threading.Timer(.05, cancel.set)
        timer.start()
        try:
            with self.assertRaises(Cancelled):
                run_tool([sys.executable, '-c', 'import time; time.sleep(5)'], cancel=cancel)
        finally:
            timer.join()

    def test_output_limits_apply_to_both_drained_pipes(self):
        exact = run_tool([sys.executable, '-c', 'import os; os.write(1,b"x"*100)'], max_bytes=100)
        self.assertEqual(exact, b'x' * 100)
        command = [sys.executable, '-c',
                   'import os; os.write(2,b"y"*131072); os.write(1,b"x"*131072)']
        self.assertEqual(len(run_tool(command, max_bytes=131072)), 131072)
        with self.assertRaisesRegex(MediaError, 'exceeds budget'):
            run_tool(command, max_bytes=100)
        with self.assertRaisesRegex(MediaError, '^Media tool rejected input$'):
            run_tool([sys.executable, '-c', 'import os; os.write(2,b"private")'], reject_stderr=True)

    def test_invalid_limits_and_descendant_pipes(self):
        for timeout in (float('nan'), float('inf'), True, 0):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                run_tool([sys.executable, '-c', 'pass'], timeout=timeout)
        with self.assertRaises(ValueError):
            run_tool([sys.executable, '-c', 'pass'], max_bytes=True)
        if hasattr(__import__('os'), 'fork'):
            command = [sys.executable, '-c',
                       'import os,time; pid=os.fork(); time.sleep(5) if pid==0 else None']
            with self.assertRaisesRegex(MediaError, 'timed out'):
                run_tool(command, timeout=.1)

    def test_sanitized_failure(self):
        with self.assertRaisesRegex(MediaError, '^Media tool rejected input$'):
            run_tool([sys.executable, '-c', 'import sys; sys.stderr.write("private"); sys.exit(1)'])


@unittest.skipUnless(shutil.which('ffprobe') and shutil.which('ffmpeg'), 'FFmpeg tools unavailable')
class MediaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_click_silence_rates_channels_short_and_clipping(self):
        for rate in (44100, 48000):
            for channels in (1, 2):
                for count in (1, rate // 10):
                    path = self.root / 'fixture.wav'
                    with wave.open(str(path), 'wb') as out:
                        out.setparams((channels, 2, rate, 0, 'NONE', 'not compressed'))
                        # A timing click with full-scale samples; no animal class label.
                        samples = [32767 if i == count // 2 else 0 for i in range(count)]
                        out.writeframes(b''.join(struct.pack('<h', v) * channels for v in samples))
                    report = inspect_media(path)
                    self.assertEqual(report['audio']['decoded_sample_frames'], count)
                    self.assertEqual(report['audio']['sample_rate'], rate)
                    self.assertEqual(report['audio']['channels'], channels)
                    self.assertEqual(report['video_frame_count'], 0)
                    self.assertIsNone(report['sync']['offset_seconds'])

    def test_odd_length_eight_bit_pcm_and_gradual_clock_skew(self):
        source = self.root / 'short.wav'
        with wave.open(str(source), 'wb') as out:
            out.setparams((1, 1, 44100, 0, 'NONE', 'not compressed'))
            out.writeframes(b'\x80')
        self.assertEqual(inspect_media(source)['audio']['decoded_sample_frames'], 1)
        with wave.open(str(source), 'wb') as out:
            out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            out.writeframes(b'\x00\x00' * 19200)
        target = self.root / 'skew.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source), '-af',
                        'asetpts=PTS*1.005', '-c:a', 'pcm_s16le', str(target)], check=True)
        audio = inspect_media(target)['audio']
        # Small adjacent errors can accumulate without any single large gap.
        self.assertEqual(audio['discontinuity_count'], 0)
        self.assertEqual(audio['clock_status'], 'drifting')
        # Decoder packet partitioning changes across FFmpeg versions. The last
        # packet's starting drift need not equal the full recording's 2 ms skew.
        # Keep a strict positive bounded drift check rather than pinning packets.
        from fractions import Fraction
        deviation = Fraction(audio['max_clock_deviation_seconds'])
        self.assertGreater(deviation, Fraction(1, 1000))
        self.assertLessEqual(deviation, Fraction(3, 1000))

    def test_original_and_resampled_click_alignment(self):
        for rate in (44100, 48000):
            path = self.root / 'click.wav'
            with wave.open(str(path), 'wb') as out:
                out.setparams((2, 2, rate, 0, 'NONE', 'not compressed'))
                out.writeframes(b''.join(struct.pack('<hh', 32767 if i == rate // 20 else 0,
                                                   32767 if i == rate // 20 else 0)
                                         for i in range(rate // 10)))
            audio = decode_audio(path, inspect_media(path))
            meta = audio['metadata']
            self.assertEqual(meta['original_sample_frames'], rate // 10)
            self.assertEqual(meta['model_sample_frames'], 1600)
            values = [v[0] for v in struct.iter_unpack('<f', audio['model_pcm'])]
            self.assertLessEqual(abs(max(range(len(values)), key=lambda i: abs(values[i])) - 800), 1)
            with self.assertRaises(MediaError):
                decode_audio(path, inspect_media(path), max_pcm_bytes=100)

    def test_missing_audio_nonzero_start_and_vfr(self):
        path = self.root / 'fixture.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:r=10:d=0.5',
                        '-vf', "setpts='2/TB+if(lt(N,2),N,2*N-2)/(10*TB)'",
                        '-fps_mode', 'vfr', '-c:v', 'ffv1', str(path)], check=True)
        report = inspect_media(path)
        self.assertIsNone(report['audio'])
        rows = report['video_pts']
        self.assertEqual(len(rows), 5)
        self.assertEqual([row['pts'] for row in rows], [2000, 2100, 2200, 2400, 2600])
        self.assertEqual([row['duration'] for row in rows], ['1/10', '1/10', '1/5', '1/5', '1/10'])

    def test_multiple_audio_tracks_preserve_first_track_and_probe_only_selected_frames(self):
        # Synthetic media only: extra copies of a short PCM track are not animals
        # or benchmark labels. Stream-copy keeps the selected clock/PCM identical.
        single = self.root / 'single.mkv'
        multiple = self.root / 'multiple.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:r=10:d=0.5',
            '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=mono', '-t', '0.5',
            '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'ffv1', '-c:a', 'pcm_s16le', str(single)], check=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(single), '-map', '0:v:0',
            *[value for _ in range(12) for value in ('-map', '0:a:0')],
            '-c', 'copy', str(multiple)], check=True)
        expected = inspect_media(single)
        self.assertEqual(expected['container_start_seconds'], '0')
        from backend.audio_visual import media
        original_runner, calls = media.run_tool, []

        def record(command, **kwargs):
            calls.append((command, kwargs))
            return original_runner(command, **kwargs)

        with patch.object(media, 'run_tool', side_effect=record):
            actual = inspect_media(multiple)
        self.assertEqual(actual['audio'], expected['audio'])
        self.assertEqual(expected['audio_stream_count'], 1)
        self.assertEqual(actual['audio_stream_count'], 12)
        self.assertEqual(actual['video_stream_index'], 0)
        self.assertEqual(actual['audio']['stream_index'], 1)
        self.assertEqual(actual['video_pts'], expected['video_pts'])
        self.assertEqual(actual['video_frame_count'], expected['video_frame_count'])
        self.assertEqual(decode_audio(multiple, actual)['original_pcm'],
                         decode_audio(single, expected)['original_pcm'])
        frame_calls = [(command, limits) for command, limits in calls if '-show_frames' in command]
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(frame_calls), 2)
        self.assertEqual({command[command.index('-select_streams') + 1] for command, _ in frame_calls}, {'0', '1'})
        self.assertTrue(all(limits['max_bytes'] <= media.MAX_PROBE_BYTES for _, limits in calls))
        self.assertTrue(all(a[1]['max_bytes'] > b[1]['max_bytes'] for a, b in zip(calls, calls[1:])))
        self.assertTrue(all(a[1]['timeout'] > b[1]['timeout'] for a, b in zip(calls, calls[1:])))
        self.assertNotIn('-show_frames', calls[0][0])

    def test_encoded_audio_offset_and_silence(self):
        source = self.root / 'silence.wav'
        with wave.open(str(source), 'wb') as out:
            out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            out.writeframes(b'\x00\x00' * 4800)
        offset = self.root / 'offset.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-itsoffset', '0.25', '-i', str(source),
                        '-c:a', 'pcm_s16le', str(offset)], check=True)
        report = inspect_media(offset)
        self.assertEqual(report['container_start_seconds'], '1/4')
        self.assertEqual(report['audio']['decoded_start_pts'], 250)
        self.assertEqual(report['audio']['clock_status'], 'available')
        pcm = decode_audio(offset, report)
        self.assertEqual(pcm['metadata']['original_sample_frames'], 4800)
        self.assertEqual(set(pcm['original_pcm']), {0})
        encoded = self.root / 'encoded.m4a'
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source), '-c:a', 'aac',
                        str(encoded)], check=True)
        encoded_report = inspect_media(encoded)
        decoded = decode_audio(encoded, encoded_report)
        self.assertEqual(decoded['metadata']['original_sample_frames'],
                         encoded_report['audio']['decoded_sample_frames'])
        # The decoded padded AAC length is canonical, not the pre-encode WAV length.
        self.assertGreaterEqual(decoded['metadata']['original_sample_frames'], 4800)

    def test_aac_click_priming_and_negative_alignment_correction(self):
        from backend.audio_visual.contracts import AudioClock, VideoFrame, intersecting_frames, seconds
        source = self.root / 'click.wav'
        with wave.open(str(source), 'wb') as out:
            out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            out.writeframes(b''.join(struct.pack('<h', 32767 if i == 2400 else 0)
                                     for i in range(4800)))
        encoded = self.root / 'click.m4a'
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source), '-c:a', 'aac', str(encoded)], check=True)
        report = inspect_media(encoded)
        pcm = decode_audio(encoded, report)
        values = [v[0] for v in struct.iter_unpack('<f', pcm['original_pcm'])]
        # Fixture verifies decoder priming was applied, rather than shifting the
        # source click by a whole AAC block. This is not device-sync calibration.
        peak = max(range(len(values)), key=lambda i: abs(values[i]))
        self.assertLessEqual(abs(peak - 2400), 4)
        audio = report['audio']
        clock = AudioClock(audio['sample_rate'], len(values), 1,
                           audio['decoded_start_pts'] * seconds(audio['time_base']))
        frames = [VideoFrame(0, 0, '1/100', '1/10'), VideoFrame(1, 10, '1/100', '1/10')]
        self.assertEqual(intersecting_frames(clock, 2400, 2401, frames), [0])
        self.assertEqual(intersecting_frames(clock, 2400, 2401, frames, '-1/10'), [])

    def test_audio_gap_and_full_scale_values_are_explicit(self):
        source = self.root / 'source.wav'
        with wave.open(str(source), 'wb') as out:
            out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            out.writeframes(struct.pack('<h', -32768) * 9600)
        pcm = decode_audio(source, inspect_media(source))
        self.assertEqual(pcm['metadata']['full_scale_sample_values'], 9600)
        target = self.root / 'gap.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source), '-af',
                        "asetpts='PTS+gte(N,2048)*0.1/TB'", '-c:a', 'pcm_s16le', str(target)], check=True)
        report = inspect_media(target)
        self.assertEqual(report['audio']['clock_status'], 'discontinuous')
        self.assertGreater(report['audio']['discontinuity_count'], 0)

    def test_truncated_pcm_body_and_source_changes_rejected(self):
        path = self.root / 'actual.wav'
        with wave.open(str(path), 'wb') as out:
            out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            out.writeframes(b'\x00\x00' * 4800)
        content = path.read_bytes()
        path.write_bytes(content[:-100])
        with self.assertRaisesRegex(MediaError, 'Truncated RIFF'):
            inspect_media(path)
        path.write_bytes(content)
        report = inspect_media(path)
        path.write_bytes(content[:-2] + b'\x01\x00')
        with self.assertRaisesRegex(MediaError, 'does not match inspected source'):
            decode_audio(path, report)
        # Also protect inspection itself from a file being swapped after probing.
        path.write_bytes(content)
        from backend.audio_visual import media
        original_runner = media.run_tool
        def swap_after_probe(*args, **kwargs):
            result = original_runner(*args, **kwargs)
            path.write_bytes(content[:-2] + b'\x01\x00')
            return result
        with patch.object(media, 'run_tool', side_effect=swap_after_probe):
            with self.assertRaisesRegex(MediaError, 'Input changed'):
                inspect_media(path)

    def test_float_pcm_nan_rejected(self):
        source = self.root / 'float.wav'
        raw = self.root / 'float.raw'
        raw.write_bytes(struct.pack('<f', float('nan')) * 4800)
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', '48000', '-ac', '1',
                        '-i', str(raw), '-c:a', 'pcm_f32le', str(source)], check=True)
        with self.assertRaisesRegex(MediaError, 'Nonfinite decoded PCM'):
            decode_audio(source, inspect_media(source))

    def test_self_contained_formats_exclude_local_file_playlists(self):
        source = self.root / 'other-source.wav'
        with wave.open(str(source), 'wb') as out:
            out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            out.writeframes(b'\x00\x00' * 4800)
        playlist = self.root / 'playlist.video'
        playlist.write_text("ffconcat version 1.0\nfile 'other-source.wav'\n")
        with self.assertRaises(MediaError):
            inspect_media(playlist)
        self.assertEqual(inspect_media(source)['audio']['decoded_sample_frames'], 4800)

    def test_malformed_truncated_and_source_budget(self):
        path = self.root / 'broken.wav'
        for content in (b'not media', b'RIFF\x00\x00\x00\x00WAVE'):
            path.write_bytes(content)
            with self.assertRaises(MediaError):
                inspect_media(path)
        with self.assertRaises(MediaError):
            inspect_media(path, max_source_bytes=1)


if __name__ == '__main__':
    unittest.main()
