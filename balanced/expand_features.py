"""Three mask anchors per dog. The independent model only sees masked pixels."""
import zipfile,numpy as np,cv2,sys,time,json,concurrent.futures
from pathlib import Path
p=Path(__file__).resolve().parent
v=p/'work/expand'
cv2.setNumThreads(1)
Y,X=np.mgrid[:128,:128]
grid=np.dstack((X,Y)).astype('f')
def main_component(mask):
    n,lab,stats,centers=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n<2:return np.zeros_like(mask,bool)
    score=stats[1:,4]/(1+((centers[1:]-64)**2).sum(1)/620)
    return lab==score.argmax()+1
def parts(raw,b):
    a,y,c,d,x,z,s=b
    bounds=(X>=(a-x)*128/s-2)&(X<(c-x)*128/s+2)&(Y>=(y-z)*128/s-2)&(Y<(d-z)*128/s+2)
    obj,h,m,jaw,neck=raw.transpose(2,0,1)>np.array([104,115,110,125,119])[:,None,None]
    dog=main_component(obj&bounds)
    if dog.sum()<bounds.sum()*.14 or dog.sum()>.975*bounds.sum():dog[:]=0
    head=main_component(h&dog)
    if head.sum()<max(40,.025*dog.sum()):head[:]=0
    muzzle=main_component(m&head)
    if not 10<muzzle.sum()<.7*head.sum():muzzle[:]=0
    jaw=main_component(jaw&head)
    if not 10<jaw.sum()<.5*head.sum():jaw[:]=0
    neck=main_component(neck&dog&~head)
    if not 15<neck.sum()<.38*dog.sum() or not head.any():neck[:]=0
    return np.array([dog,head,muzzle,jaw,neck])
def build(job):
    j,raw=job
    dst=v/f'feature{j}.npz'
    if dst.exists():return
    with np.load(v/f'crop{j}.npz') as data:
        images=data['gray'];bounds=data['bounds']
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    output=np.zeros((len(images),12,5,128,128),bool)
    motion=np.zeros((len(images),12,5,4),np.float32)
    tensors=np.zeros((len(images),12,5,64,64),np.uint8)
    for r,seq in enumerate(images):
        for k in range(3):
            anchor=4*k+2
            orig=raw[r,k].transpose(1,2,0).copy()
            for step,offsets in [(1,[0,1]),(-1,[-1,-2])]:
                warped=orig
                for offset in offsets:
                    i=anchor+offset
                    if offset:
                        field=dis.calc(seq[i],seq[i-step],None)
                        warped=cv2.remap(warped,grid+field,None,cv2.INTER_NEAREST)
                    output[r,i]=parts(warped,bounds[r,i])
        prev=None
        for i,(im,masks) in enumerate(zip(seq,output[r])):
            gray=np.where(masks[0],im,0).astype('uint8')
            if i and prev.any() and gray.any():
                flow=-dis.calc(gray,prev,None)
                center=np.median(flow[masks[0]],axis=0)
                speed=np.linalg.norm(flow-center,axis=2)
            else:flow=None
            for a,mask in enumerate(masks):
                if not mask.any():continue
                # Tight region crops preserve small facial details without background.
                yy,xx=np.where(mask)
                side=max(np.ptp(xx),np.ptp(yy))+5
                trans=np.float32([[1,0,(side-xx.min()-xx.max())/2],[0,1,(side-yy.min()-yy.max())/2]])*(64/side)
                tensors[r,i,a]=cv2.warpAffine(np.where(mask,im,0).astype('uint8'),trans,(64,64))
                if flow is not None:
                    motion[r,i,a]=[*np.median(flow[mask],axis=0),np.mean(speed[mask]),mask.mean()]
            prev=gray
    np.savez_compressed(dst,pixels=tensors,masks=np.packbits(output,axis=-1),motion=motion)
if __name__=='__main__':
    lo,hi=map(int,sys.argv[1:])
    with concurrent.futures.ThreadPoolExecutor(3) as workers:
        for first in range(lo,hi,8):
            src=v/f'masks{first}.npz'
            for trial in range(600):
                if src.exists():
                    try:
                        with np.load(src) as f:keys=f['keys'];maps=f['maps']
                        break
                    except (ValueError,OSError,EOFError,zipfile.BadZipFile):pass
                time.sleep(1)
            else:raise RuntimeError(str(src))
            jobs=[]
            for i in np.unique(keys[:,0]):
                jobs.append((i,maps[keys[:,0]==i].reshape(-1,3,5,128,128)))
            list(workers.map(build,jobs))
            if first%160==0:print(first,flush=True)
