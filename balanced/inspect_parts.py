from pathlib import Path
import json,numpy as np,cv2
w=Path(__file__).parent/'work'
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))
sil=np.load(w/'sil.npy','r')
points=np.load(w/'points.npy')
samples=[]
for f in sorted(w.glob('anat*.npz'),key=lambda f:int(f.stem[4:])):
    with np.load(f) as z:samples.extend(zip(z['ids'],z['m']))
print(len(samples), (np.array([m.max((1,2)) for i,m in samples])>90).sum(0))
imgs=[]
seen=set()
for i,m in samples:
    if r[i][0]+r[i][1] in seen or not sil[i].any() or r[i][3]!=0:continue
    seen.add(r[i][0]+r[i][1])
    a=cv2.resize(t[i],(158,158))
    cv2.drawContours(a,cv2.findContours(cv2.resize(sil[i],(158,158)),cv2.RETR_EXTERNAL,2)[0],-1,(255,255,255),1)
    for mask,color in zip(m,[(50,220,50),(230,30,250),(255,170,0),(0,130,255),(50,50,240)]):
        sel=cv2.resize(mask,(158,158))>90
        a[sel]=.4*a[sel]+.6*np.array(color)
    for x,y in points[i]*158/252:
        if np.isfinite(x):cv2.circle(a,(round(x),round(y)),1,(0,255,255),-1)
    cv2.putText(a,str(i),(1,15),0,.45,(255,255,255))
    imgs.append(a)
for j in range(0,len(imgs)-39,40):
    cv2.imwrite(str(w/f'q{j}.jpg'),np.array(imgs[j:j+40]).reshape(5,8,158,158,3).transpose(0,2,1,3,4).reshape(790,1264,3))
