from pathlib import Path
import cv2,json,numpy as np,concurrent.futures
w=Path(__file__).resolve().parent/'work'
v=w/'expand'
pool=json.loads((v/'extra.json').read_text())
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
    cv2.imwrite(str(v/f'extras{j//30}.jpg'),out)
with concurrent.futures.ThreadPoolExecutor(5) as ex:
    list(ex.map(sheet,range(0,len(pool),30)))

def strips(j):
    out=np.zeros((10*140,3*418,3),'uint8')
    for k,e in enumerate(pool[j:j+30]):
        t=e['peak_cs']
        cap=cv2.VideoCapture(str(w/f'p{t}.avi'))
        mid=round(t/4)-e['start_cs']//4
        x,y=k//10*418,k%10*140
        for n in range(17):
            assert cap.grab()
            if n not in [8,10,12,14,16]:continue
            frame=cap.retrieve()[1]
            for h,key in enumerate(['caller','second']):
                a,b,c,d,_=e[key][min(max(mid+n-12,0),len(e[key])-1)]
                s=max(d-b,c-a)*1.12
                u=x+52+(n-8)//2*72
                z=y+h*68
                out[z:z+66,u:u+66]=cv2.warpAffine(frame,np.float32([[1,0,(s-a-c)/2],[0,1,(s-b-d)/2]])*66/s,(66,66))
        cv2.putText(out,str(j+k),(x,y+30),0,.46,(0,240,255))
        cv2.putText(out,'B',(x+10,y+96),0,.47,(255,215,40))
        cap.release()
    cv2.imwrite(str(v/f'extram{j//30}.jpg'),out)
with concurrent.futures.ThreadPoolExecutor(6) as ex:list(ex.map(strips,range(0,len(pool),30)))


