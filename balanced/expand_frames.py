import cv2,numpy as np,torch,tensorrt as trt,hashlib,json,sys,time
from pathlib import Path
w=Path(__file__).resolve().parent/'work'
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.cuda.init()
buf=(w.parents[1]/'backend/assets/tensorrt/dog-1280.engine').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='98349572f8bb8d6b2cf1a26c39607618ac81b352f612c8f7444091cd555d9019'
log=trt.Logger(trt.Logger.ERROR)
runtime=trt.Runtime(log)
engine=runtime.deserialize_cuda_engine(buf[4+int.from_bytes(buf[:4],'little'):])
ctx=engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
names=[engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
print(names,[engine.get_tensor_shape(n) for n in names],engine.get_tensor_profile_shape(names[0],0),flush=True)
inp,out=names
ctx.set_input_shape(inp,(4,3,1280,1280))
mem=torch.empty(ctx.update_device_memory_size_for_shapes(),dtype=torch.uint8,device='cuda')
ctx.set_device_memory(mem.data_ptr(),mem.numel())
print('device workspace',mem.numel(),flush=True)
def tensor(n):
    return torch.empty(tuple(ctx.get_tensor_shape(n)),device='cuda',dtype=torch.float16 if engine.get_tensor_dtype(n)==trt.float16 else torch.float32)
X,Y=map(tensor,names)
ctx.set_tensor_address(inp,X.data_ptr())
ctx.set_tensor_address(out,Y.data_ptr())
def detect(batch):
    x=torch.as_tensor(np.stack((batch+[batch[-1]]*3)[:4]),device='cuda').permute(0,3,1,2).flip(1)
    X.fill_(114/255)
    X[:,:,280:1000]=torch.nn.functional.interpolate(x.float(),scale_factor=2,mode='bilinear',align_corners=False)/255
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    res=[]
    for b in Y[:len(batch)].float().cpu().numpy():
        b=b.T
        b=b[b[:,4]>.24]
        b[:,:4]/=2
        b[:,1]-=140
        b[:,:2]-=b[:,2:4]/2
        idx=cv2.dnn.NMSBoxes(b[:,:4].tolist(),b[:,4].tolist(),.24,.48)
        boxes=[]
        for k in idx:
            a,c,u,v,q=b[k,:5]
            if u*v<360:continue
            boxes.append([max(0,round(a)),max(0,round(c)),min(640,round(a+u)),min(360,round(c+v)),round(float(q),3)])
        res.append(boxes)
    return res
def get(i,ns):
    c=cv2.VideoCapture(str(w/f'p{i}.avi'))
    frames=[]
    for n in range(max(ns)+1):
        assert c.grab()
        if n in ns:frames.append(c.retrieve()[1])
    return frames
audio=np.memmap(w/'play.raw','<i2','r')
def interval(i):
    x=audio[(i-40)*160:(i+41)*160]
    hz=np.fft.rfftfreq(len(x),1/16000)
    x=np.fft.irfft(np.fft.rfft(x)*((hz>270)&(hz<4100)))
    e=np.convolve(np.sqrt((x.reshape(81,160)**2).mean(1)),[.25,.5,.25],'same')
    k=35+e[35:47].argmax()
    noise=np.percentile(e,15)
    threshold=noise+.17*(e[k]-noise)
    def edge(step):
        for j in range(k+3*step,k+(20 if step<0 else 26)*step,step):
            if max(e[j],e[j+step])<=threshold:return int(j)
        return int(k+step*(12 if step<0 else 17))
    return i+min(38,edge(-1))-40,i+max(44,edge(1))-39
sys.path.insert(0,str(w.parent))
from select_tracks import event
rank=json.loads((w/'rank.json').read_text())
scores={int(i):(float(p),float(a),float(q)) for i,p,a,q in np.load(w/'scores.npy')}
peaks=np.array([e['peak_cs'] for e in json.loads((w.parent/'play.json').read_text())])
pool=[]
for k,i in enumerate(rank[3200:4200],3200):
    file=w/f'q{i}.json'
    if not file.exists() or file.stat().st_size<5 or min(abs(peaks-i))<35:continue
    p,a,q=scores[i]
    if p<.55 or a<.94:continue
    dst=w/f'f{i}.json'
    if not dst.exists():
        l,h=interval(i)
        ns=list(range(l//4-round(i/4)+12,(h+3)//4-round(i/4)+12))
        old=dict(zip([8,11,13,16],json.loads((w/f'b{i}.json').read_text())))
        missing=[n for n in ns if n not in old]
        if missing:
            frames=get(i,missing)
            for z in range(0,len(missing),4):old.update(zip(missing[z:z+4],detect(frames[z:z+4])))
        dst.write_text(json.dumps([l,h,[old[n] for n in ns]]))
    e=event(i,k)
    if e:pool.append(dict(e,activity=a,audio_peak=p,strength=q,prior_reject=False))
    if len(pool)>=300:break
pool.sort(key=lambda e:e['peak_cs'])
(w/'expand/extra.json').write_text(json.dumps(pool))
print(len(pool))
