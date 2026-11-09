"""Optional isolated CPU audio interpreter; bounded private IPC, no model imports here."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

MAX_RESULT_BYTES = 32 * 1024 * 1024
WORKER_SCRIPT = Path(__file__).with_name('worker.py')


def stop_process_tree(process):
    """Stop only the process group/tree created for this stage."""
    if os.name == 'nt':
        try:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)


def child_environment():
    # The audio child does not need API tokens, cloud variables, or PYTHONPATH.
    allowed = ('PATH', 'SystemRoot', 'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE',
               'TEMP', 'TMP', 'TMPDIR', 'HOME', 'USERPROFILE', 'LOCALAPPDATA',
               'APPDATA', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH')
    result = {key: os.environ[key] for key in allowed if key in os.environ}
    result.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='2', PYTHONIOENCODING='utf-8',
                  PYTHONDONTWRITEBYTECODE='1')
    return result


def read_worker_result(path, *, max_bytes=MAX_RESULT_BYTES):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= max_bytes:
        raise ValueError('Audio worker result unavailable or exceeds budget')
    with path.open('rb') as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError('Audio worker result exceeds budget')
    value = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite worker JSON')))
    if (not isinstance(value, dict) or set(value) != {'metadata', 'events', 'windows'}
            or not isinstance(value['metadata'], dict)
            or not isinstance(value['events'], list) or len(value['events']) > 10000
            or not isinstance(value['windows'], list) or len(value['windows']) > 20000):
        raise ValueError('Invalid audio worker result structure')
    # The application publisher independently checks clocks, categories and scores.
    return value['metadata'], value['events'], value['windows']


def analyze_in_subprocess(source, config, python, cancel, *, timeout=1200,
                          max_result_bytes=MAX_RESULT_BYTES):
    from .media import Cancelled
    if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
            or type(max_result_bytes) is not int or not 0 < max_result_bytes <= MAX_RESULT_BYTES):
        raise ValueError('Invalid isolated audio limits')
    source, config, python = Path(source).absolute(), Path(config).absolute(), Path(python).absolute()
    # Preserve venv executable symlinks; resolving one selects the base interpreter.
    if source.is_symlink() or not source.is_file() or config.is_symlink() or not config.is_file():
        raise ValueError('Expected local audio source and configuration')
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('Explicit audio interpreter unavailable')
    if cancel is not None and cancel.is_set():
        raise Cancelled('Audio processing cancelled')
    with tempfile.TemporaryDirectory(prefix='.audio-worker-', dir=source.parent) as folder:
        output = Path(folder) / 'result.json'
        command = [str(python), '-I', str(WORKER_SCRIPT), '--source', str(source),
                   '--config', str(config), '--output', str(output),
                   '--max-result-bytes', str(max_result_bytes)]
        options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, env=child_environment(), **options)
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if cancel is not None and cancel.is_set():
                    raise Cancelled('Audio processing cancelled')
                if time.monotonic() >= deadline:
                    raise RuntimeError('Isolated audio processing timed out')
                if output.exists() and (output.is_symlink() or output.stat().st_size > max_result_bytes):
                    raise ValueError('Audio worker result exceeds budget')
                time.sleep(.05)
            if process.returncode:
                raise RuntimeError('Isolated audio processing failed')
            if cancel is not None and cancel.is_set():
                raise Cancelled('Audio processing cancelled')
            return read_worker_result(output, max_bytes=max_result_bytes)
        finally:
            stop_process_tree(process)
