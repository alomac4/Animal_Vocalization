"""Bounded noncommercial DogFLW inference via an isolated existing TF process.

Mouth-region candidates require anatomical review. Coordinates are not visibility
confidence, mouth aperture, behavioral labels, or vocalizer identity.
"""
import hashlib
import io
import json
import os
import re
from pathlib import Path
import queue
import threading
import subprocess
import tempfile
import time

import numpy as np
from .contracts import integer, seconds

MODELS = {
    'dog_face_localizer.tflite': (17268364, 'bf13f179335cec6046f5f158e218d4f5ef577f04af2896dbe8afbddc1e814b9d'),
    'dog_face_landmarks_full.tflite': (11549008, '4036cd3d332f75be99e267b414ab74e08d4c3a2d4e123d5df7db543b995dcaca'),
}
MAX_CROPS = 128
MAX_TOTAL_BYTES = 128 * 1024 * 1024


def validate_rgb(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or not all(4 <= n <= 1024 for n in rgb.shape[:2])):
        raise ValueError('Expected uint8 RGB dog crop, 4..1024 pixels per axis')
    return rgb


def letterbox(rgb, size=224):
    """PIL bilinear resize; actual rounded per-axis scales govern inversion."""
    from PIL import Image
    validate_rgb(rgb)
    integer(size, 'letterbox size', 4)
    if size > 512:
        raise ValueError('Letterbox size exceeds budget')
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
    px, py = (size-rw)//2, (size-rh)//2
    resized = np.asarray(Image.fromarray(rgb).resize((rw, rh), Image.Resampling.BILINEAR))
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[py:py+rh, px:px+rw] = resized
    geometry = {'source_wh': [width, height], 'resize_wh': [rw, rh],
                'padding_xy': [px, py], 'scale_xy': [rw/width, rh/height], 'size': size}
    return (canvas.astype(np.float32) / 255)[None], geometry


def face_geometry(box, geometry):
    """Published min/max endpoint canonicalization, then explicit context crop.

    The publisher's run_bbox_tflite sorts opposite corners; these regression
    outputs are not guaranteed to arrive ordered. Preserve raw values and flags.
    Unlike its clipping example, out-of-range outputs remain rejected here.
    """
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (1, 4) or not np.isfinite(box).all() or (box < 0).any() or (box > 1).any():
        raise ValueError('Unavailable invalid normalized face box')
    raw = box[0].tolist()
    ax, ay, bx, by = raw
    reordered = {'x': ax > bx, 'y': ay > by}
    x1, y1, x2, y2 = min(ax,bx), min(ay,by), max(ax,bx), max(ay,by)
    if x1 == x2 or y1 == y2:
        raise ValueError('Unavailable empty face box')
    width, height = geometry['source_wh']; rw, rh = geometry['resize_wh']
    px, py = geometry['padding_xy']; size = geometry['size']
    left, right = (x1*size-px)*width/rw, (x2*size-px)*width/rw
    top, bottom = (y1*size-py)*height/rh, (y2*size-py)*height/rh
    clipped = [max(0., left), max(0., top), min(float(width), right), min(float(height), bottom)]
    left, top, right, bottom = clipped
    if right-left < 4 or bottom-top < 4:
        raise ValueError('Unavailable tiny or padding-only predicted face')
    bw, bh = right-left, bottom-top
    crop = [max(0, int(np.floor(left-.1*bw))), max(0, int(np.floor(top-.1*bh))),
            min(width, int(np.ceil(right+.1*bw))), min(height, int(np.ceil(bottom+.1*bh)))]
    return {'face_box_xyxy': clipped, 'landmark_crop_xyxy': crop,
            'face_box_raw_normalized_xyxy': raw,
            'face_box_canonical_normalized_xyxy': [x1,y1,x2,y2],
            'face_box_axes_reordered': reordered,
            'face_box_intersected_dog_crop': clipped != [(x1*size-px)*width/rw, (y1*size-py)*height/rh,
                                                        (x2*size-px)*width/rw, (y2*size-py)*height/rh]}


def landmark_input(rgb, crop):
    from PIL import Image
    validate_rgb(rgb)
    x1, y1, x2, y2 = crop
    if (any(type(x) is not int for x in crop) or not 0 <= x1 < x2 <= rgb.shape[1]
            or not 0 <= y1 < y2 <= rgb.shape[0]):
        raise ValueError('Invalid original dog crop geometry')
    resized = Image.fromarray(rgb[y1:y2, x1:x2]).resize((384, 384), Image.Resampling.BILINEAR)
    return (np.asarray(resized, dtype=np.float32)/255)[None]


def project_landmarks(output, crop):
    points = np.asarray(output, dtype=np.float64)
    if points.shape != (1, 92) or not np.isfinite(points).all():
        raise ValueError('Unavailable nonfinite or malformed landmarks')
    points = points.reshape(46, 2)
    x1, y1, x2, y2 = crop
    mapped = points * [x2-x1, y2-y1] + [x1, y1]
    outside = ((points < 0) | (points > 1)).any(axis=1)
    mouth = mapped[35:46]
    # Publisher renderer grouping is only a provisional region; no lip-pair claim.
    candidate = None if outside[35:46].any() else [float(mouth[:, 0].min()), float(mouth[:, 1].min()),
                                                 float(mouth[:, 0].max()), float(mouth[:, 1].max())]
    if candidate is not None and (candidate[2]-candidate[0] < 2 or candidate[3]-candidate[1] < 2):
        candidate = None
    return {'landmarks_dog_crop_xy': mapped.tolist(), 'outside_normalized_crop_count': int(outside.sum()),
            'mouth_region_candidate_xyxy': candidate, 'mouth_region_indices': list(range(35,46)),
            'mouth_region_requires_manual_review': True, 'anatomical_index_mapping_verified': False,
            'per_point_visibility': None, 'mouth_aperture': None, 'source_assignment': None}


def read_crop(path, expected_hash):
    """Check array header before allocating; never load object arrays or archives."""
    path = Path(path)
    if path.suffix != '.npy' or not path.is_file() or path.stat().st_size > 4*1024*1024:
        raise ValueError('Expected bounded local numeric .npy crop')
    with path.open('rb') as handle:
        raw = handle.read(4*1024*1024+1)
    if len(raw) > 4*1024*1024:
        raise ValueError('Crop bytes exceed bounded input budget')
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Crop content hash mismatch')
    handle = io.BytesIO(raw)
    version = np.lib.format.read_magic(handle)
    if version == (1,0): shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
    elif version == (2,0): shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
    else: raise ValueError('Unsupported numeric crop format')
    if dtype != np.dtype('uint8') or len(shape) != 3 or shape[2] != 3 or not all(4 <= n <= 1024 for n in shape[:2]):
        raise ValueError('Invalid numeric crop header')
    rgb = np.load(io.BytesIO(raw), allow_pickle=False)
    return validate_rgb(rgb), len(raw)


WORKER = r'''
import hashlib, json, sys, time
import numpy as np
import tensorflow as tf
threads=int(sys.argv[2]) if len(sys.argv)>2 else 2
if not 1<=threads<=16: raise ValueError('Invalid thread count')
tf.config.threading.set_intra_op_parallelism_threads(threads)
tf.config.threading.set_inter_op_parallelism_threads(2)
models={}; timings={}
for key, filename, expected in json.loads(sys.argv[1]):
    with open(filename,'rb') as handle: digest=hashlib.sha256(handle.read()).hexdigest()
    if digest != expected: raise ValueError('Model content mismatch')
    start=time.perf_counter()
    model=tf.lite.Interpreter(model_path=filename,num_threads=threads)
    model.allocate_tensors()
    ins=model.get_input_details(); outs=model.get_output_details()
    if len(ins)!=1 or len(outs)!=1: raise ValueError('Unexpected tensor contract')
    expected_shape=(1,224,224,3) if key=='face' else (1,384,384,3)
    expected_out=(1,4) if key=='face' else (1,92)
    if tuple(ins[0]['shape'])!=expected_shape or tuple(outs[0]['shape'])!=expected_out: raise ValueError('Unexpected tensor shape')
    if ins[0]['dtype']!=np.float32 or outs[0]['dtype']!=np.float32: raise ValueError('Unexpected tensor dtype')
    models[key]=(model,ins[0]['index'],outs[0]['index'],expected_shape)
    timings[key]={'allocation_seconds':time.perf_counter()-start,'invoke_seconds':[]}
print(json.dumps({'ready':True,'tensorflow_version':tf.__version__,'allocation_seconds':{k:v['allocation_seconds'] for k,v in timings.items()}}),flush=True)
for line in sys.stdin:
    request=json.loads(line)
    if request.get('stop'): break
    key=request['model']; model,inp,out,shape=models[key]
    x=np.load(request['input'],allow_pickle=False)
    if x.dtype!=np.float32 or tuple(x.shape)!=shape or not np.isfinite(x).all() or x.min()<0 or x.max()>1: raise ValueError('Invalid input')
    model.set_tensor(inp,x)
    start=time.perf_counter(); model.invoke(); elapsed=time.perf_counter()-start
    y=model.get_tensor(out)
    timings[key]['invoke_seconds'].append(elapsed)
    print(json.dumps({'model':key,'output':y.tolist() if np.isfinite(y).all() else None,'invoke_seconds':elapsed}),flush=True)
'''


def validate_manifest(manifest):
    """Return per-crop identity metadata for a bounded research manifest."""
    if (not isinstance(manifest, dict) or manifest.get('schema_version') != '1.0'
            or manifest.get('purpose') != 'noncommercial_research'
            or set(manifest) - {'schema_version','purpose','crops','source_sha256'}):
        raise ValueError('Explicit noncommercial research manifest required')
    if 'source_sha256' in manifest and (not isinstance(manifest['source_sha256'],str)
            or not re.fullmatch('[0-9a-f]{64}',manifest['source_sha256'])):
        raise ValueError('Invalid original source SHA-256')
    rows = manifest.get('crops')
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CROPS:
        raise ValueError('Crop batch must contain 1..128 entries')
    metadata, seen, total = [], set(), 0
    required = {'crop_id','recording_id','tracklet_id','original_frame_index','pts','time_base','path','sha256'}
    for row in rows:
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError('Unsupported crop metadata contract')
        for field in ('crop_id','recording_id','tracklet_id'):
            if not isinstance(row[field], str) or not row[field] or len(row[field]) > 256:
                raise ValueError('Missing scoped crop metadata')
        if row['crop_id'] in seen: raise ValueError('Duplicate crop ID')
        seen.add(row['crop_id'])
        integer(row['original_frame_index'], 'original frame index')
        if type(row['pts']) is not int or not isinstance(row['time_base'],str) or seconds(row['time_base']) <= 0:
            raise ValueError('Expected exact original frame PTS/time base')
        if not isinstance(row['path'], str) or not isinstance(row['sha256'], str) or not re.fullmatch('[0-9a-f]{64}',row['sha256']):
            raise ValueError('Expected crop path/hash')
        path = Path(row['path'])
        if not path.is_file(): raise ValueError('Missing crop')
        total += path.stat().st_size
        if total > MAX_TOTAL_BYTES: raise ValueError('Total batch crop byte budget exceeded')
        metadata.append({k:row[k] for k in required - {'path'}})
    return rows, metadata


def pinned_model_specs(models):
    specs = []
    for key, (name, (size,digest)) in zip(('face','landmarks'), MODELS.items()):
        path=Path(models)/name
        if not path.is_file() or path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Pinned model content mismatch')
        specs.append((key,str(path.resolve()),digest))
    return specs


class FaceWorkerSession:
    """One isolated TF process reused for every crop batch of a job.

    Starting TensorFlow and allocating both interpreters dominates small batches;
    a session pays that once. Each batch keeps the 128-crop/byte limits, and any
    error, cancellation or deadline closes the process so it is never reused.
    """

    def __init__(self, models, tensorflow_python, *, threads=2):
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError('Face worker threads must be 1..16')
        self.specs = pinned_model_specs(models)
        self.tensorflow_python = tensorflow_python
        self.threads = threads
        self.process = None
        self.ready = None
        self.loaded = None
        self.temporary = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self, deadline, cancel):
        if self.process is not None:
            return
        started = time.perf_counter()
        self.temporary = tempfile.TemporaryDirectory(prefix='av-dog-face-batch-')
        directory = Path(self.temporary.name)
        self.input_path = directory/'input.npy'
        self.stderr = (directory/'worker.stderr').open('w')
        from .worker_runtime import child_environment
        env=dict(child_environment(),TF_CPP_MIN_LOG_LEVEL='2')
        self.process=subprocess.Popen([str(self.tensorflow_python),'-u','-c',WORKER,json.dumps(self.specs),str(self.threads)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,env=env)
        self.messages=queue.Queue(maxsize=2)
        process, messages = self.process, self.messages
        def read_lines():
            try:
                while True:
                    line=process.stdout.readline(131073)
                    messages.put(line)
                    if not line or len(line)>131072:break
            except (OSError,ValueError):
                try:messages.put_nowait('')
                except queue.Full:pass
        threading.Thread(target=read_lines,daemon=True).start()
        self.ready=self.receive(deadline, cancel)
        if self.ready.get('ready') is not True: raise RuntimeError('Worker did not initialize')
        self.loaded=time.perf_counter()-started

    def receive(self, deadline, cancel):
        limit=min(deadline,time.perf_counter()+45)
        while True:
            if cancel is not None and cancel.is_set():
                from .media import Cancelled
                raise Cancelled('Dog face processing cancelled')
            remaining=limit-time.perf_counter()
            if remaining<=0:raise TimeoutError('Isolated dog-face worker exceeded deadline')
            try:line=self.messages.get(timeout=min(.1,remaining))
            except queue.Empty:continue
            if not line or len(line)>131072:raise RuntimeError('Isolated dog-face worker failed')
            return json.loads(line)

    def run(self, manifest, *, timeout_seconds=180, cancel=None):
        started=time.perf_counter()
        if type(timeout_seconds) not in (int,float) or not np.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 600:
            raise ValueError('Batch deadline must be 1..600 seconds')
        rows, metadata = validate_manifest(manifest)
        deadline=started+timeout_seconds
        try:
            reused = self.process is not None
            self.start(deadline, cancel)
            start=time.perf_counter(); validation_seconds=start-started
            results=[]; invokes={'face':[],'landmarks':[]}
            def invoke(key, x):
                np.save(self.input_path,x,allow_pickle=False)
                self.process.stdin.write(json.dumps({'model':key,'input':str(self.input_path)})+'\n');self.process.stdin.flush()
                answer=self.receive(deadline, cancel)
                if answer.get('model') != key: raise RuntimeError('Unexpected worker response')
                elapsed=answer['invoke_seconds']
                if type(elapsed) not in (float,int) or not np.isfinite(elapsed) or elapsed<0:
                    raise RuntimeError('Invalid worker timing')
                invokes[key].append(elapsed)
                return answer['output']
            actual_input_bytes=0
            for row, identity in zip(rows,metadata):
                rgb,crop_bytes=read_crop(row['path'],row['sha256'])
                actual_input_bytes += crop_bytes
                if actual_input_bytes > MAX_TOTAL_BYTES:
                    raise ValueError('Actual total crop byte budget exceeded')
                x,geometry=letterbox(rgb)
                prediction=invoke('face',x)
                result={**identity,'dog_crop_size_wh':[rgb.shape[1],rgb.shape[0]],'letterbox':geometry}
                try:
                    face=face_geometry(prediction,geometry)
                except ValueError:
                    results.append({**result,'status':'unavailable','reason':'invalid_or_tiny_predicted_face'})
                    continue
                landmark_output=invoke('landmarks',landmark_input(rgb,face['landmark_crop_xyxy']))
                try:
                    projected=project_landmarks(landmark_output,face['landmark_crop_xyxy'])
                except ValueError:
                    results.append({**result,**face,'status':'unavailable','reason':'invalid_predicted_landmarks'})
                    continue
                results.append({**result,**face,**projected,'status':'predicted_requires_review'})
        except BaseException:
            self.close()
            raise
        def timing(values):
            return {'count':len(values),'first_invoke_seconds':values[0] if values else None,
                    'subsequent_invoke_seconds':values[1:], 'total_invoke_seconds':sum(values)}
        return {'schema_version':'1.0','purpose':'noncommercial_research','crops':results,
            'source_sha256':manifest.get('source_sha256'),'license':'CC-BY-NC-4.0',
            'model_hashes':{k:v[1] for k,v in MODELS.items()},'tensorflow_version':self.ready['tensorflow_version'],
            'worker_startup_and_allocation_seconds':0.0 if reused else self.loaded,
            'worker_reused':reused,'allocation_seconds':self.ready['allocation_seconds'],
            'model_runtime':{k:timing(v) for k,v in invokes.items()},
            'input_and_model_validation_seconds':validation_seconds,'total_wall_seconds':time.perf_counter()-started,
            'automatic_enrollment_enabled':False,'limitations':['No per-point visibility or anatomical lip-pair mapping.',
              'Predicted mouth envelope requires manual overlay review; not aperture or barking evidence.',
              'Dog crop track IDs are caller metadata, never model-predicted source identities.']}

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            try:
                if process.poll() is None:
                    process.stdin.write('{"stop":true}\n');process.stdin.flush()
                    process.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            if process.poll() is None: process.kill();process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                try:stream.close()
                except OSError:pass
        if getattr(self, 'stderr', None) is not None:
            self.stderr.close(); self.stderr = None
        if self.temporary is not None:
            self.temporary.cleanup(); self.temporary = None


def run_batch(manifest, models, tensorflow_python, *, timeout_seconds=180, cancel=None, threads=2):
    """One-shot isolated TF worker; parent retains Pillow and all identity data."""
    validate_manifest(manifest)
    if type(timeout_seconds) not in (int,float) or not np.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 600:
        raise ValueError('Batch deadline must be 1..600 seconds')
    with FaceWorkerSession(models, tensorflow_python, threads=threads) as session:
        return session.run(manifest, timeout_seconds=timeout_seconds, cancel=cancel)
