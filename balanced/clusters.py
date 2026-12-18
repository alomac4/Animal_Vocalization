import numpy as np,json
from pathlib import Path
w=Path(__file__).parent/'work'
d=np.load(w/'scores.npy')
i,p,a,q=d.T
print(len(i),i[-1],np.percentile(q,[50,80,90,95,99]))
r=[]
for s in range(0,27349,20):
    b=(i>=s*100)&(i<s*100+2000)
    r.append((round(sum(q[b]**2),2),s,sum(q[b]>.35),round(max(q[b],default=0),2)))
print(sorted(r,reverse=True)[:50])
print([(s,sum((i>=s*100)&(i<(s+1000)*100)&(q>.4))) for s in range(0,27349,1000)])
