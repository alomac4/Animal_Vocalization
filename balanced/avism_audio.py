"""Prepare log mel patches and optionally extract pre-PCA Google VGGish features."""
from pathlib import Path
import wave
import argparse
import numpy as np

DATA = Path(__file__).resolve().parent/'work/avism/datasets/test'


def patches(path):
    with wave.open(str(path),'rb') as f:
        assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,2)
        pcm = np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')
    x = pcm.reshape(-1,16000,2).mean(-1)/32768.
    frames = np.lib.stride_tricks.sliding_window_view(x,400,axis=1)[:,::160][:,:96]
    mag = np.abs(np.fft.rfft(frames*np.hanning(401)[:-1],512))
    def mel(hz):
        return 1127*np.log(1+hz/700.)
    bins = mel(np.linspace(0,8000,257))[:,None]
    edges = np.linspace(mel(125),mel(7500),66)
    ramps = (bins-edges[:-1])/np.diff(edges)
    bank = np.maximum(0,np.minimum(ramps[:,:-1],1-ramps[:,1:]))
    bank[0] = 0
    return np.log(mag@bank+.01).astype(np.float32)


def extract(ckpt,x):
    import tensorflow as tf
    reader = tf.train.load_checkpoint(str(ckpt))
    def params(layer):
        prefix = 'vggish/'+layer+'/'
        return [tf.convert_to_tensor(reader.get_tensor(prefix+n)) for n in ['weights','biases']]
    x = tf.convert_to_tensor(x[...,None])
    for group in [['conv1'],['conv2'],['conv3/conv3_1','conv3/conv3_2'],['conv4/conv4_1','conv4/conv4_2']]:
        for layer in group:
            w,b = params(layer)
            x = tf.nn.relu(tf.nn.conv2d(x,w,1,'SAME')+b)
        x = tf.nn.max_pool2d(x,2,2,'SAME')
    x = tf.reshape(x,[-1,6*4*512])
    for layer in ['fc1/fc1_1','fc1/fc1_2','fc2']:
        w,b = params(layer)
        x = tf.nn.relu(tf.matmul(x,w)+b)
    return x.numpy()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path)
    ckpt = parser.parse_args().checkpoint
    batches = {}
    (DATA/'LogMel').mkdir(exist_ok=True)
    for p in sorted((DATA/'WAV').glob('dogs_*.wav')):
        x = patches(p)
        assert x.shape==(len(list((DATA/'JPEGImages'/p.stem).glob('*.jpg'))),96,64)
        assert np.isfinite(x).all()
        batches[p.stem] = x
        np.save(DATA/'LogMel'/(p.stem+'.npy'),x)
        print(p.stem,x.shape,x.min(),x.max())
    if ckpt:
        x = np.concatenate(list(batches.values()))
        out = extract(ckpt,x)
        assert out.shape==(len(x),128) and np.isfinite(out).all() and out.std()>0
        (DATA/'FEATAudios').mkdir(exist_ok=True)
        i = 0
        for name,batch in batches.items():
            np.save(DATA/'FEATAudios'/(name+'.npy'),out[i:i+len(batch)])
            i += len(batch)
        print('VGGish',out.shape,out.min(),out.max())
