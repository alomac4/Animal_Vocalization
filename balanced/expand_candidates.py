from pathlib import Path
import json,sys,cv2,numpy as np,concurrent.futures
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
from select_tracks import event
w=p/'work'
v=w/'expand'
v.mkdir(exist_ok=True)
prev=json.loads((p/'play.json').read_text())
old=np.array([e['peak_cs'] for e in prev])
skip=set()
for name,tags in json.loads((p/'choices.json').read_text()).items():
    for e,tag in zip(json.loads((w/f'{name}.json').read_text()),tags):
        if tag=='x':skip.add(e['peak_cs'])
scores={int(i):(float(s),float(a),float(q)) for i,s,a,q in np.load(w/'scores.npy')}
pool=[]
for k,i in enumerate(json.loads((w/'rank.json').read_text())[:3200]):
    if min(abs(old-i))<25 or i in (1298744,1489160):continue
    e=event(i,k)
    if not e:continue
    e['prior_reject']=i in skip
    e['audio_peak'],e['activity'],e['strength']=scores[i]
    pool.append(e)
pool.sort(key=lambda e:e['peak_cs'])
print(len(pool),sum(not e['prior_reject'] for e in pool),flush=True)
(v/'pool.json').write_text(json.dumps(pool))
cv2.setNumThreads(1)
def sheet(j):
    out=np.zeros((6*138,5*224,3),'uint8')
    for k,e in enumerate(pool[j:j+30]):
        t=e['peak_cs']
        cap=cv2.VideoCapture(str(w/f'p{t}.avi'))
        for n in range(13):assert cap.grab()
        im=cap.retrieve()[1]
        cap.release()
        mid=round(t/4)-e['start_cs']//4
        for key,color in [('caller',(20,240,255)),('second',(255,215,40))]:
            a,b,c,d,_=e[key][mid]
            cv2.rectangle(im,(a,b),(c,d),color,3)
        x,y=k%5*224,k//5*138
        out[y:y+126,x:x+224]=cv2.resize(im,(224,126),interpolation=cv2.INTER_AREA)
        cv2.putText(out,str(j+k)+('  prev X' if e['prior_reject'] else ''),(x+4,y+136),0,.38,(220,220,220))
    cv2.imwrite(str(v/f's{j//30}.jpg'),out)
with concurrent.futures.ThreadPoolExecutor(5) as ex:
    list(ex.map(sheet,range(0,len(pool),30)))
