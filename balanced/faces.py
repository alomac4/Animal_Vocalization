from pathlib import Path
import json,numpy as np, tensorflow as tf
from PIL import Image
w=Path(__file__).resolve().parent/'work'
import sys
if '--test960' in sys.argv:
    w=w/'test960'
    sys.argv.remove('--test960')
if '--dense' in sys.argv:
    w=w/'dense'
    sys.argv.remove('--dense')
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))
def load(name):
    m=tf.lite.Interpreter(model_path=str(Path(__file__).resolve().parents[1]/'backend/assets/audio/dogflw'/('dog_face_'+name+'.tflite')),num_threads=2)
    m.allocate_tensors()
    def run(im):
        m.set_tensor(m.get_input_details()[0]['index'],np.asarray(im,dtype='f')[None]/255)
        m.invoke()
        return m.get_tensor(m.get_output_details()[0]['index'])[0]
    return run
loc,pts=load('localizer'),load('landmarks_full')
import sys
start,end=map(int,sys.argv[1:]) if len(sys.argv)>1 else (0,len(r))
name='points.npy' if start==0 else f'points{start}.npy'
o=np.lib.format.open_memmap(w/name,'w+','float32',(len(r),46,2))
o[:]=np.nan
for i,(*_,a,b,c,d,x,y,s) in enumerate(r):
    if not start<=i<end:continue
    if i%1000==0:print(i,flush=True)
    A,B,C,D=np.rint((np.array([a,b,c,d])-[x,y,x,y])*252/s).astype(int)
    im=Image.fromarray(t[i,B:D,A:C,::-1])
    scale=224/max(im.size)
    size=tuple(round(scale*z) for z in im.size)
    off=(224-np.array(size))//2
    canvas=Image.new('RGB',(224,224))
    canvas.paste(im.resize(size,2),tuple(off))
    box=loc(canvas).reshape(2,2)
    if not ((box>=0)&(box<=1)).all():continue
    l,h=np.sort(np.clip((box*224-off)/scale,0,im.size),axis=0)
    if min(h-l)*s/252<17:continue
    lo=np.maximum(0,np.floor(l-.1*(h-l))).astype(int)
    hi=np.minimum(im.size,np.ceil(h+.1*(h-l))).astype(int)
    xy=pts(im.crop((*lo,*hi)).resize((384,384),2)).reshape(46,2)
    if ((xy>=0)&(xy<=1)).all():o[i]=xy*(hi-lo)+lo+[A,B]
o.flush()
