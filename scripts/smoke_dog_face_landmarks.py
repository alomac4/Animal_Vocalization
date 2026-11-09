"""One-frame noncommercial DogFLW TFLite compatibility smoke, offline only.

Run with primary venv; --tensorflow-python selects the EXISTING isolated TF env.
No downloads, dependencies, anatomical mouth aperture or source labels are inferred.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_audio_visual_events import write_atomic_new

MODELS = {
    'dog_face_localizer.tflite': (17268364, 'bf13f179335cec6046f5f158e218d4f5ef577f04af2896dbe8afbddc1e814b9d'),
    'dog_face_landmarks_full.tflite': (11549008, '4036cd3d332f75be99e267b414ab74e08d4c3a2d4e123d5df7db543b995dcaca'),
}
WORKER = '''
import json, sys, time
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
t0=time.perf_counter()
interpreter=tf.lite.Interpreter(model_path=sys.argv[1],num_threads=2)
interpreter.allocate_tensors()
inputs=interpreter.get_input_details(); outputs=interpreter.get_output_details()
if len(inputs)!=1 or len(outputs)!=1: raise ValueError('Expected single input/output')
x=np.load(sys.argv[2],allow_pickle=False)
if x.dtype!=np.float32 or tuple(x.shape)!=tuple(inputs[0]['shape']): raise ValueError('Input shape/dtype mismatch')
if not np.isfinite(x).all() or x.min()<0 or x.max()>1: raise ValueError('Invalid RGB input range')
load=time.perf_counter()-t0
interpreter.set_tensor(inputs[0]['index'],x)
t0=time.perf_counter(); interpreter.invoke(); cold=time.perf_counter()-t0
y=interpreter.get_tensor(outputs[0]['index'])
if not np.isfinite(y).all(): raise ValueError('Nonfinite TFLite output')
print(json.dumps({'tensorflow_version':tf.__version__,'input_shape':x.shape,'output_shape':y.shape,'output':y.tolist(),'allocation_seconds':load,'first_invoke_seconds':cold}))
'''


def invoke(interpreter, model, image, directory, size):
    import numpy as np
    from PIL import Image
    # Parent owns decoding/resizing; isolated worker receives numeric RGB only.
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    temporary = directory / 'input.npy'
    np.save(temporary, (np.asarray(image, dtype=np.float32)/255)[None], allow_pickle=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='2')
    result = subprocess.run([str(interpreter), '-c', WORKER, str(model), str(temporary)],
                            capture_output=True, text=True, timeout=45, env=env)
    if result.returncode:
        # No raw subprocess diagnostics/paths are published as model results.
        raise RuntimeError('Isolated TensorFlow could not execute pinned TFLite model; inspect local runtime separately')
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--dog-box', required=True, type=int, nargs=4)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--tensorflow-python', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    import numpy as np
    from PIL import Image
    started = time.perf_counter()
    try:
        if args.output.exists(): raise ValueError('Output already exists')
        for name, (size, digest) in MODELS.items():
            path = args.models / name
            if (not path.is_file() or path.stat().st_size != size
                    or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
                raise ValueError('Pinned model size/hash mismatch')
        if not args.image.is_file() or args.image.stat().st_size > 16*1024*1024:
            raise ValueError('Expected bounded local frame image')
        with Image.open(args.image) as source:
            w, h = source.size
            if not 1 <= w <= 4096 or not 1 <= h <= 4096: raise ValueError('Frame size exceeds pilot budget')
            image = source.convert('RGB')
        x1,y1,x2,y2 = args.dog_box
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h: raise ValueError('Dog box outside original frame')
        dog = image.crop((x1,y1,x2,y2)); dw,dh = dog.size
        scale = min(224/dw,224/dh); rw,rh = round(dw*scale),round(dh*scale)
        px,py = (224-rw)//2,(224-rh)//2
        canvas = Image.new('RGB',(224,224),(0,0,0))
        canvas.paste(dog.resize((rw,rh),Image.Resampling.BILINEAR),(px,py))
        with tempfile.TemporaryDirectory(prefix='av-dogflw-') as temporary:
            directory=Path(temporary)
            face=invoke(args.tensorflow_python,args.models/'dog_face_localizer.tflite',canvas,directory,224)
            box=np.asarray(face.pop('output'),dtype=np.float64)
            if box.shape!=(1,4) or not np.isfinite(box).all() or (box<0).any() or (box>1).any():
                raise ValueError('Invalid normalized face box; no silent clamping')
            box=box[0]*224
            left,right=sorted(((box[0]-px)/scale,(box[2]-px)/scale))
            top,bottom=sorted(((box[1]-py)/scale,(box[3]-py)/scale))
            left,right=max(0,left),min(dw,right); top,bottom=max(0,top),min(dh,bottom)
            if right-left<4 or bottom-top<4: raise ValueError('Predicted face too small/unavailable')
            bw,bh=right-left,bottom-top
            # Integer crop bounds are explicit so output back-projection matches pixels.
            crop=(max(0,int(np.floor(left-.1*bw))),max(0,int(np.floor(top-.1*bh))),
                  min(dw,int(np.ceil(right+.1*bw))),min(dh,int(np.ceil(bottom+.1*bh))))
            points=invoke(args.tensorflow_python,args.models/'dog_face_landmarks_full.tflite',dog.crop(crop),directory,384)
            xy=np.asarray(points.pop('output'),dtype=np.float64)
            if xy.shape!=(1,92) or not np.isfinite(xy).all(): raise ValueError('Invalid landmark output')
            xy=xy.reshape(46,2)
            outside=int(((xy<0)|(xy>1)).any(axis=1).sum())
            mapped=xy*np.array([crop[2]-crop[0],crop[3]-crop[1]])+np.array([crop[0]+x1,crop[1]+y1])
        report={'schema_version':'1.0','purpose':'one_frame_noncommercial_compatibility_only',
            'source_image_sha256':hashlib.sha256(args.image.read_bytes()).hexdigest(),
            'frame_size':[w,h],'dog_box_xyxy':args.dog_box,
            'letterbox_resize_wh':[rw,rh],'letterbox_padding_xy':[px,py],'letterbox_nominal_scale':scale,'dog_box_provenance':'caller_supplied_box_not_verified_ground_truth',
            'face_box_xyxy_in_dog_crop':[left,top,right,bottom],'face_crop_integer_xyxy_in_dog_crop':list(crop),
            'landmarks_original_image_xy':mapped.tolist(),'landmarks_outside_normalized_crop':outside,
            'localizer_runtime':face,'landmark_runtime':points,'total_wall_seconds':time.perf_counter()-started,
            'model_hashes':{name:value[1] for name,value in MODELS.items()},'license':'CC-BY-NC-4.0',
            'anatomical_index_mapping_verified':False,'mouth_aperture':None,'bark_source_label':None,
            'automatic_enrollment_enabled':False,
            'limitations':['One frame, not a sequence or attribution/landmark accuracy benchmark.',
                'No per-point visibility confidence; occluded anatomy may be hallucinated.',
                'Two separate isolated processes include independent TensorFlow startup; not warmed pipeline latency.',
                'Crop envelope is model prediction; manual anatomical overlay review remains required.']}
        write_atomic_new(args.output,report)
        print('Pinned localizer and 46-point landmark inference completed; no mouth/source accuracy claim.')
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(2,f'Dog face smoke failed: {exc}\n')


if __name__=='__main__': main()
