"""Isolated audio IPC and portable drain boundaries; no real models or Windows host."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from backend.audio_visual.media import Cancelled, MediaError, run_tool_threaded
from backend.audio_visual.worker_runtime import analyze_in_subprocess, child_environment, read_worker_result, stop_process_tree
from backend.settings import Settings


class AudioWorkerRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root/'input.video'; self.source.write_bytes(b'fixture')
        self.config = self.root/'audio.json'; self.config.write_text('{}')

    def tearDown(self):
        self.temp.cleanup()

    def script(self, body):
        path = self.root/'fixture_worker.py'
        path.write_text("import pathlib,sys,time,json\noutput=pathlib.Path(sys.argv[sys.argv.index('--output')+1])\n"+body)
        return path

    def test_real_child_returns_private_bounded_result_then_cleans_it(self):
        script = self.script("output.write_text(json.dumps({'metadata':{'fixture':True},'events':[],'windows':[]}))\n")
        with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
            result = analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3)
        self.assertEqual(result,({'fixture':True},[],[]))
        self.assertFalse(list(self.root.glob('.audio-worker-*')))

    def test_proposal_only_phase_is_an_explicit_child_flag(self):
        script = self.script("output.write_text(json.dumps({'metadata':{'skip':'--skip-matching' in sys.argv},'events':[],'windows':[]}))\n")
        with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
            self.assertEqual(analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3)[0],{'skip':False})
            self.assertEqual(analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3,matching=False)[0],{'skip':True})
            with self.assertRaises(ValueError):
                analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3,matching='no')
        self.assertFalse(list(self.root.glob('.audio-worker-*')))

    def test_matching_child_receives_phase_one_result_instead_of_rescoring(self):
        script = self.script(
            "prior=None\n"
            "if '--prior' in sys.argv:\n"
            "    prior=json.loads(pathlib.Path(sys.argv[sys.argv.index('--prior')+1]).read_text())\n"
            "output.write_text(json.dumps({'metadata':{'prior':prior},'events':[],'windows':[]}))\n")
        prior = ({'config': {'a': 1}}, [{'event_id': 'e'}], [{'scores': [0.5]}])
        with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
            result = analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3,prior=prior)
            self.assertEqual(result[0]['prior'], {'metadata': prior[0], 'events': prior[1], 'windows': prior[2]})
            self.assertIsNone(analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3)[0]['prior'])
            with self.assertRaises(ValueError):
                analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3,
                                      matching=False,prior=prior)
        self.assertFalse(list(self.root.glob('.audio-worker-*')))

    def test_prior_result_must_match_configuration_and_source_bytes(self):
        import hashlib
        from backend.audio_visual.application import reuse_prior_result
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        config = {'model': 'panns'}
        good = ({'config': config, 'source_sha256': digest}, [], [])
        self.assertIs(reuse_prior_result(self.source, config, good)[0], good[0])
        for bad in (({'config': {'model': 'other'}, 'source_sha256': digest}, [], []),
                    ({'config': config, 'source_sha256': '0'*64}, [], []),
                    ({'config': config, 'source_sha256': digest, 'bark_matching': {}}, [], []),
                    ({'config': config}, []), 'not-a-result'):
            with self.assertRaises(ValueError):
                reuse_prior_result(self.source, config, bad)

    def test_real_child_cancellation_cleans_private_result_directory(self):
        script = self.script("time.sleep(10)\n")
        cancel = threading.Event(); timer = threading.Timer(.15,cancel.set); timer.start()
        started=time.monotonic()
        try:
            with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
                with self.assertRaises(Cancelled):
                    analyze_in_subprocess(self.source,self.config,Path(sys.executable),cancel,timeout=3)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic()-started,3)
        self.assertFalse(list(self.root.glob('.audio-worker-*')))

    def test_real_child_timeout_and_failure_leave_no_ipc(self):
        script = self.script("time.sleep(10)\n")
        with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
            with self.assertRaisesRegex(RuntimeError,'timed out'):
                analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=.15)
        self.assertFalse(list(self.root.glob('.audio-worker-*')))
        script=self.script("raise SystemExit(2)\n")
        with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
            with self.assertRaisesRegex(RuntimeError,'failed'):
                analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3)
        self.assertFalse(list(self.root.glob('.audio-worker-*')))

    def test_oversized_child_result_is_rejected_and_cleaned(self):
        script = self.script("output.write_bytes(b'x'*2000)\n")
        with patch('backend.audio_visual.worker_runtime.WORKER_SCRIPT', script):
            with self.assertRaisesRegex(ValueError,'budget'):
                analyze_in_subprocess(self.source,self.config,Path(sys.executable),None,timeout=3,max_result_bytes=1000)
        self.assertFalse(list(self.root.glob('.audio-worker-*')))

    def test_result_nonfinite_wrong_structure_and_symlink_rejected(self):
        result=self.root/'result.json'
        for body in ('{"metadata":{},"events":[],"windows":[NaN]}','[]','{"metadata":{},"events":[],"windows":[],"extra":1}'):
            result.write_text(body)
            with self.assertRaises(ValueError):read_worker_result(result)
        link=self.root/'link.json'
        try:link.symlink_to(result)
        except (OSError,NotImplementedError):return
        with self.assertRaises(ValueError):read_worker_result(link)

    def test_child_environment_omits_server_credentials_and_forces_cpu(self):
        with patch.dict(os.environ,{'PATH':'fixturepath','BARK_API_TOKEN':'fixtureprivate','AWS_SECRET_ACCESS_KEY':'fixtureprivate','PYTHONPATH':'fixtureprivate','CUDA_VISIBLE_DEVICES':'0'},clear=True):
            env=child_environment()
        self.assertEqual(env['PATH'],'fixturepath');self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'')
        self.assertNotIn('BARK_API_TOKEN',env);self.assertNotIn('AWS_SECRET_ACCESS_KEY',env);self.assertNotIn('PYTHONPATH',env)

    def test_audio_interpreter_is_optional_path_and_preserves_legacy_default(self):
        settings=Settings(token='fixture',runtime=self.root/'jobs',weights=self.root/'unused.pt',inference_python=Path(sys.executable))
        self.assertIsNone(settings.audio_visual_python)
        with self.assertRaises(ValueError):replace(settings,audio_visual_python='not-a-path')

    def test_settings_load_preserves_explicit_audio_path_and_rejects_invalid_values(self):
        path=self.root/'server-fixture.json'
        config={'token':'a'*48,'weights':'fixture.pt','breed_weights':'breed.pt',
                'inference_python':sys.executable,'audio_visual_python':'fixture-audio-python'}
        path.write_text(json.dumps(config))
        with patch.dict(os.environ,{'BARK_CONFIG':str(path),'BARK_API_TOKEN':'a'*48}):
            self.assertEqual(Settings.load().audio_visual_python,Path('fixture-audio-python'))
            for value in ('',True,123):
                config['audio_visual_python']=value;path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):Settings.load()

    def test_windows_cleanup_targets_only_owned_pid_without_shell(self):
        class Process:
            pid=1234
            def poll(self):return 0
            def wait(self,timeout):return 0
        with patch('backend.audio_visual.worker_runtime.os.name','nt'),patch('backend.audio_visual.worker_runtime.subprocess.run') as run:
            stop_process_tree(Process())
        self.assertEqual(run.call_args.args[0],['taskkill','/PID','1234','/T','/F'])
        self.assertNotIn('shell',run.call_args.kwargs)


class ThreadedMediaDrainTests(unittest.TestCase):
    def test_real_binary_stdout_and_stderr_drained_without_retaining_stderr(self):
        output=run_tool_threaded([sys.executable,'-c',"import os;os.write(1,b'abc\\x00');os.write(2,b'private')"],max_bytes=100,timeout=3)
        self.assertEqual(output,b'abc\x00')
        with self.assertRaises(MediaError):
            run_tool_threaded([sys.executable,'-c',"import os;os.write(2,b'private')"],reject_stderr=True,timeout=3)

    def test_real_stdout_and_stderr_budget_boundaries(self):
        for descriptor in (1,2):
            with self.assertRaisesRegex(MediaError,'budget'):
                run_tool_threaded([sys.executable,'-c',f"import os;os.write({descriptor},b'x'*10000)"],max_bytes=100,timeout=3)

    def test_real_timeout_and_cancellation_bound_reader_cleanup(self):
        command=[sys.executable,'-c','import time;time.sleep(10)']
        started=time.monotonic()
        with self.assertRaisesRegex(MediaError,'timed out'):run_tool_threaded(command,timeout=.15)
        self.assertLess(time.monotonic()-started,3)
        cancel=threading.Event();timer=threading.Timer(.15,cancel.set);timer.start()
        try:
            with self.assertRaises(Cancelled):run_tool_threaded(command,cancel=cancel,timeout=3)
        finally:timer.cancel()


if __name__=='__main__':unittest.main()
