"""Atomic M1 artifacts in a new directory; recording.json is the completion marker."""
import csv
import io
import json
import os
from pathlib import Path


def write_run(directory, metadata, events, windows):
    directory = Path(directory)
    # Validate all serialization before creating any output.
    files = {'events.jsonl': ''.join(json.dumps(e, allow_nan=False) + '\n' for e in events),
             'model_windows.json': json.dumps(windows, allow_nan=False) + '\n'}
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=['event_id', 'start_sample', 'end_sample',
        'sample_rate', 'proposal_category', 'boundary_status', 'attribution_status', 'identity_status'])
    writer.writeheader()
    writer.writerows({k: row[k] for k in writer.fieldnames} for row in events)
    files['events.csv'] = buffer.getvalue()
    # Publish metadata last: consumers must require it before opening the run.
    files['recording.json'] = json.dumps(metadata, indent=2, allow_nan=False) + '\n'
    directory.mkdir(parents=True, exist_ok=False)
    try:
        for name, content in files.items():
            temporary = directory / '.write.tmp'
            with temporary.open('x', encoding='utf-8', newline='') as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, directory / name)
    except BaseException:
        import shutil
        shutil.rmtree(directory)
        raise


def write_json_new(path, value):
    """Publish a complete new JSON file atomically, refusing an existing target."""
    import tempfile
    path = Path(path)
    content = json.dumps(value, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.av-json-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
