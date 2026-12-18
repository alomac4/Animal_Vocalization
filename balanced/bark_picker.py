"""Local Bark Picker server. Run with -I -S -B. No remote requests or model loading."""
import collections
import functools
import json
import secrets
import sqlite3
import subprocess
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE / 'diverse'
FF = HERE.parent / 'backend/tools/ffmpeg/ffmpeg.exe'


def encode(x):
    return json.dumps(x, separators=(',', ':')).encode()


def catalogue():
    rows = {}
    groups = collections.defaultdict(list)
    with (D/'events.jsonl').open(encoding='utf8') as events, (D/'frames.jsonl').open(encoding='utf8') as frames:
        for i,line in enumerate(events):
            r=json.loads(line)
            uid=r['id']
            if uid in rows or r['reel_start'] != i*31:
                raise ValueError('Unexpected clip order')
            boxes=[]
            for n in range(31):
                frame=json.loads(next(frames))
                if frame['event_id']!=uid or frame['frame']!=i*31+n:
                    raise ValueError('Unexpected frame order')
                boxes.append({b['local']:b['bbox'] for b in frame['tracks']})
            lo=15+(r['start']-r['peak'])//4
            hi=15+(r['end']-1-r['peak'])//4
            if not 0<=lo<=15<=hi<=30:
                raise ValueError(uid)
            # Keep model predictions out of the client.
            rows[uid]=dict(id=uid, video=r['video'], peak=r['peak'], ids=r['ids'], boxes=boxes,
                           first=lo,last=hi,frame=i*31)
            groups[r['video']].append((not r['balanced'], -r['audio_check']['bark'],uid))
    # Rotate through sources, favoring stronger bark sounds within each queue.
    queue=[uid for _,_,uid in sorted((j,i,z[2]) for i,items in groups.items()
                                    for j,z in enumerate(sorted(items)))]
    return rows,queue


class Store:
    def __init__(self,folder,rows,queue):
        self.rows,self.queue=rows,queue
        folder.mkdir(parents=True,exist_ok=True)
        self.path=folder/'progress.sqlite3'
        self.snapshot=folder/'labels.json'
        with sqlite3.connect(self.path) as c:
            c.execute('CREATE TABLE IF NOT EXISTS steps (rev INTEGER PRIMARY KEY, uid TEXT, edit TEXT, undone INTEGER DEFAULT 0)')

    def change(self,request=None):
        with sqlite3.connect(self.path,timeout=5) as c:
            c.execute('BEGIN IMMEDIATE')
            rev=c.execute('SELECT coalesce(max(rev),0) FROM steps').fetchone()[0]
            focus=None
            if request is not None:
                if request.get('rev')!=rev:
                    raise ValueError('Another window changed the labels. Reload this tab.')
                if request.get('action')=='undo':
                    last=c.execute('SELECT rev,uid FROM steps WHERE uid IS NOT NULL AND undone=0 ORDER BY rev DESC LIMIT 1').fetchone()
                    if not last:raise ValueError('Nothing to undo.')
                    focus=last[1]
                    c.execute('UPDATE steps SET undone=1 WHERE rev=?',(last[0],))
                    c.execute('INSERT INTO steps(uid) VALUES(NULL)')
                else:
                    edit=self.validate(request)
                    c.execute('INSERT INTO steps(uid,edit) VALUES(?,?)',(edit['id'],json.dumps(edit)))
                rev+=1
            active={k:v for k,v in c.execute('SELECT uid,edit FROM steps WHERE undone=0 AND uid IS NOT NULL ORDER BY rev')}
            edits=[json.loads(v) for v in active.values()]
            if request is not None:
                # Keep a ready-to-use export next to the database after every change.
                temp=self.snapshot.with_suffix('.tmp')
                temp.write_text(json.dumps(edits,indent=1),encoding='utf8')
                temp.replace(self.snapshot)
            return dict(rev=rev,edits=edits,focus=focus)

    def validate(self,r):
        e=self.rows[r['id']]
        mode=r['outcome']
        dogs=r['dogs']
        same=r.get('same',[])
        start,end=r['first'],r['last']
        if not (type(start)==type(end)==int and 0<=start<=15<=end<=30):
            raise ValueError('The interval must include the bark peak.')
        if mode not in ('visible','mixed','offscreen','unboxed','no_bark','unresolved','reject'):
            raise ValueError('Choose an outcome.')
        if not isinstance(dogs,list) or len(set(dogs))!=len(dogs) or bool(dogs)!=(mode in ('visible','mixed')):
            raise ValueError('Check the caller selection.')
        groups=check_groups(same,e['ids'])
        # Boxes joined as one dog share one label.
        dogs=sorted({k for d in dogs for k in group_of(groups,d)})
        if any(k not in e['ids'] for k in dogs):
            raise ValueError('Check the caller selection.')
        callers=[group_of(groups,d) for d in dogs]
        need=1 if mode=='unboxed' else 2
        for frame in e['boxes'][start:end+1]:
            if mode in ('unresolved','reject'):break
            if distinct(frame,groups)<need or any(not any(k in frame for k in g) for g in callers):
                raise ValueError('Track missing in this interval. Use Unsure.')
        # A human decision covers every boxed dog: picked dogs barked, the rest stayed silent.
        # Unsure and reject keep every dog unknown so they never enable training loss.
        other='unknown' if mode in ('unresolved','reject') else 'silent'
        labels={k:'barking' if k in dogs else other for k in e['ids']}
        return dict(id=e['id'],ids=e['ids'],labels=labels,same=groups,first=start+1,last=end+1,outcome=mode)


def check_groups(same,ids):
    """Validate 'same dog' groups: lists of 2+ local track keys, no key in two groups."""
    if not isinstance(same,list) or not all(isinstance(g,list) and len(g)>=2 for g in same):
        raise ValueError('Check the joined dogs.')
    keys=[k for g in same for k in g]
    if len(set(keys))!=len(keys) or any(k not in ids for k in keys):
        raise ValueError('Check the joined dogs.')
    return sorted(sorted(g) for g in same)


def group_of(groups,key):
    return next((g for g in groups if key in g),[key])


def distinct(present,groups):
    """Number of different dogs among the present track keys, counting joined boxes once."""
    return len({tuple(group_of(groups,k)) for k in present})


@functools.lru_cache(maxsize=8)
def clip(frame):
    # This reel has a keyframe every 31 frames. Keep the original H.264 video.
    with tempfile.TemporaryDirectory(dir=HERE/'work') as temp:
        dest=Path(temp)/'clip.mp4'
        subprocess.run([str(FF),'-nostdin','-v','error','-ss',f'{frame/25:.2f}',
                        '-i',str(D/'clips.mp4'),'-t','1.24','-c:v','copy','-c:a','aac',
                        '-ar','48000','-movflags','+faststart',str(dest)],
                       stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,
                       timeout=15,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return dest.read_bytes()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def send(self,data,kind='application/json',status=200):
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'; media-src 'self' blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(data)

    def route(self,post=False):
        s=self.server
        if self.headers.get('Host')!=s.host or not self.path.startswith(s.prefix):
            return self.send(b'Forbidden','text/plain',403)
        path=self.path[len(s.prefix):]
        s.activity=time.monotonic()
        store=s.store
        if post:
            if self.headers.get('Origin')!='http://'+s.host or path!='save' or self.headers.get_content_type()!='application/json':
                return self.send(b'Forbidden','text/plain',403)
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=4096:raise ValueError('Bad request')
            return self.send(encode(store.change(json.loads(self.rfile.read(size)))))
        if path=='':return self.send((HERE/'bark_picker.html').read_bytes(),'text/html; charset=utf-8')
        if path=='state':return self.send(encode(dict(queue=store.queue,**store.change())))
        if path=='ping':return self.send(b'{}')
        if path=='export':
            return self.send(encode(store.change()['edits']))
        if path.startswith('event/'):return self.send(encode(store.rows[path[6:]]))
        if path.startswith('clip/'):return self.send(clip(store.rows[path[5:]]['frame']),'video/mp4')
        self.send(b'Not found','text/plain',404)

    def handle_request(self,post):
        try:self.route(post)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
        except (KeyError,TypeError,ValueError) as err:self.send(encode(dict(error=str(err))),status=400)
        except Exception:self.send(encode(dict(error='Could not read the clip or save the label. Check disk space and reload.')),status=500)
    def do_GET(self):self.handle_request(False)
    def do_POST(self):self.handle_request(True)


def serve(folder,opener=webbrowser.open):
    if not FF.is_file() or not (D/'clips.mp4').is_file():
        raise FileNotFoundError('Missing clips.mp4 or FFmpeg.')
    rows,queue=catalogue()
    (HERE/'work').mkdir(exist_ok=True)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        server.store=Store(folder,rows,queue)
        server.host=f'127.0.0.1:{server.server_port}'
        server.prefix='/'+secrets.token_urlsafe(24)+'/'
        server.timeout=2
        server.activity=time.monotonic()
        url='http://'+server.host+server.prefix
        if not opener(url):raise RuntimeError('No default browser was available.')
        while time.monotonic()-server.activity<300:
            server.handle_request()


if __name__=='__main__':
    try:serve(D/'my_labels')
    except Exception as error:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0,str(error),'Bark Picker',16)

