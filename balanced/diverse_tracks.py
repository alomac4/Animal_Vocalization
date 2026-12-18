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
        b=b[b[:,4]>.2]
        b[:,:4]/=2
        b[:,1]-=140
        b[:,:2]-=b[:,2:4]/2
        idx=cv2.dnn.NMSBoxes(b[:,:4].tolist(),b[:,4].tolist(),.2,.48)
        boxes=[]
        for k in idx:
            a,c,u,v,q=b[k,:5]
            if u*v<360:continue
            boxes.append([max(0,round(a)),max(0,round(c)),min(640,round(a+u)),min(360,round(c+v)),round(float(q),3)])
        res.append(boxes)
    return res
# Direct detections are denser within 200 ms of the peak.
SAMPLES = [0,3,6,9,11,12,13,14,15,16,17,18,20,23,26,30]
ROOT = w/'diverse'


def appearance(im,b):
    x,y,r,d=b[:4]
    dx,dy=(r-x)//5,(d-y)//5
    patch=im[y+dy:d-dy,x+dx:r-dx]
    hist=cv2.calcHist([patch],[0,1,2],None,[6]*3,[0,256]*3)
    return np.sqrt(hist/hist.sum()).flatten()


def iou(a,b):
    x,y,r,t=a[:4]
    u,v,s,h=b[:4]
    inter=max(0,min(s,r)-max(x,u))*max(0,min(h,t)-max(y,v))
    return inter/max(1,(r-x)*(t-y)+(s-u)*(h-v)-inter)


def match(track,n,box,hist):
    last,b,app=track[-1]
    dt=n-last
    if dt>6:
        return 0
    color=float(app@hist)
    pred=b[:4]
    if len(track)>1:
        old,a,_=track[-2]
        for k in [0,1]:
            span=b[k+2]-b[k]
            shift=(b[k+2]+b[k]-a[k+2]-a[k])*.4*dt/(last-old)
            shift=max(-span*.65,min(shift,span*.65))
            pred[k]+=shift
            pred[k+2]+=shift
    overlap=max(iou(pred,box),iou(b,box)*.91)
    if overlap<.10 or (color<.23 and overlap<.65):
        return 0
    return .69*overlap+.26*color+.05*box[4]-.018*(dt-1)


def associate(images,detections):
    tracks=[]
    for n,im,boxes in zip(SAMPLES,images,detections):
        proposals=[]
        for b in boxes:
            x,y,r,d,q=b
            if r-x<8 or d-y<8 or (r-x)*(d-y)<280:
                continue
            if any(iou(b,a)>.56 for a,_ in proposals):
                continue
            proposals.append((b,appearance(im,b)))
        pairs=[]
        for i,tr in enumerate(tracks):
            for j,(b,h) in enumerate(proposals):
                s=match(tr,n,b,h)
                if s>.325:
                    pairs.append((s,i,j))
        assigned=set()
        for _,i,j in sorted(pairs,reverse=True):
            if j not in assigned and tracks[i][-1][0]!=n:
                tracks[i].append((n,*proposals[j]))
                assigned.add(j)
        for j,(b,h) in enumerate(proposals):
            if j not in assigned:
                tracks.append([(n,b,h)])
    result={}
    for tr in tracks:
        if len(tr)<2 or max(z[1][4] for z in tr)<.34:
            continue
        seq=[None]*31
        for n,b,_ in tr:
            seq[n]=b
        for (i,a,_),(j,b,_) in zip(tr,tr[1:]):
            for k in range(i+1,j):
                seq[k]=[round(u+(v-u)*(k-i)/(j-i)) for u,v in zip(a[:4],b[:4])]
                seq[k].append(round(min(a[4],b[4])*.9,3))
        result[str(len(result)+1)]=seq
    return result


def process(path):
    cap=cv2.VideoCapture(str(path))
    ims=[]
    try:
        for n in range(31):
            if not cap.grab():
                return None
            if n in SAMPLES:
                ok,im=cap.retrieve()
                if not ok or im.shape!=(360,640,3):
                    return None
                ims.append(im)
    finally:
        cap.release()
    boxes=[]
    for i in range(0,len(ims),4):
        boxes.extend(detect(ims[i:i+4]))
    return associate(ims,boxes)


def main():
    count=multi=0
    started=time.monotonic()
    seen=set()
    while True:
        done=(ROOT/'extracted.flag').is_file()
        wait=False
        for path in sorted(ROOT.glob('*/clips/*.avi')):
            if path in seen or not path.stem.isdigit():
                continue
            target=path.parents[1]/'tracks'/(path.stem+'.json')
            if not target.exists():
                data=process(path)
                if data is None:
                    if done:
                        raise ValueError(f'Cannot read 31 frames of {path}')
                    wait=True
                    continue
                target.parent.mkdir(exist_ok=True)
                temp=target.with_suffix('.tmp')
                temp.write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
                temp.replace(target)
                count+=1
                multi+=sum(v[15] is not None for v in data.values())>=2
                if count in (1,10) or count%100==0:
                    print(count,multi,path.parents[1].name,path.stem,round(time.monotonic()-started),flush=True)
            seen.add(path)
        if done and not wait:
            break
        time.sleep(1)
    print('done',count,multi,flush=True)


if __name__=='__main__':
    main()
