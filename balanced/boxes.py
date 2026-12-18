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
ctx=engine.create_execution_context()
names=[engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
print(names,[engine.get_tensor_shape(n) for n in names],engine.get_tensor_profile_shape(names[0],0),flush=True)
inp,out=names
ctx.set_input_shape(inp,(4,3,1280,1280))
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
if __name__=='__main__':
    ii=json.loads((w/'rank.json').read_text())[:int(sys.argv[1])]
    pending=[i for i in ii if not (w/f'b{i}.json').exists()]
    while pending:
        good=[i for i in pending if (w/f'p{i}.avi').exists()]
        if not good:
            time.sleep(2)
            continue
        for i in good:
            r=detect(get(i,[8,11,13,16]))
            if len(pending)==len(ii):print(i,r,flush=True)
            (w/f'b{i}.json').write_text(json.dumps(r))
            pending.remove(i)
        print(len(pending),flush=True)
