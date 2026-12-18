"""Integration test with an isolated browser profile and disposable labels."""
import sys,json,subprocess,threading,tempfile,uuid
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import bark_picker as app
from diverse_accept import apply

def check():
    rows,q=app.catalogue()
    root=here/'work'/('picker_'+uuid.uuid4().hex)
    root.mkdir()
    store=app.Store(root,rows,q)
    orig=app.Handler
    class TestHandler(orig):
        def send(self,data,kind='application/json',status=200):
            if self.path==self.server.prefix and kind.startswith('text/html'):
                data=data.replace(b'</html>',b"""<script>
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function until(test){
 for(let i=0;i<150;i++){if(test())return;await wait(80)}
 throw Error('timeout '+$('gate').innerText+' '+$('saveinfo').innerText+' '+$('note').innerText+' '+video.readyState)
}
(async()=>{
 await until(()=>ready);await wait(450);
 if(video.paused)$('start').click();
 await until(()=>video.currentTime>.07&&!video.paused);
 $('peak').click();await wait(200);
 if(!$('choices').children.length)throw Error('missing dogs');
 const prev=e.id;
 $('choices').children[0].click();await until(()=>ready&&e.id!==prev);
 await wait(500);$('undo').click();await until(()=>ready&&e.id===prev);
 await wait(500);$('multi').click();$('choices').children[0].click();$('choices').children[1].click();
 $('confirm').click();await until(()=>ready&&e.id!==prev);
 await wait(500);$('unresolved').click();await until(()=>ready&&labels.size===2);
 const shift=b=>b.dispatchEvent(new MouseEvent('click',{bubbles:true,shiftKey:true}));
 await wait(500);const prev2=e.id;shift($('choices').children[0]);shift($('choices').children[1]);
 if(!$('choices').children[0].classList.contains('linked')||groups.length!==1)throw Error('join failed');
 await wait(300);$('unboxed').click();await until(()=>ready&&e.id!==prev2);
 $('peak').click();await wait(200);
 const data=await api('export');
 if(data.length!==3||data[1].outcome!=='unresolved'||Object.values(data[0].labels).filter(x=>x==='barking').length!==2)throw Error('bad export');
 if(data[2].outcome!=='unboxed'||data[2].same.length!==1||Object.values(data[2].labels).some(x=>x!=='silent'))throw Error('bad unboxed '+JSON.stringify(data[2]));
 report('PASS')
})().catch(err=>report('FAIL '+err.message));
function report(r){document.title=r;fetch('result',{method:'POST',body:r})}
</script></html>""")
            super().send(data,kind,status)
        def do_POST(self):
            if self.path==self.server.prefix+'result':
                self.server.result=self.rfile.read(int(self.headers['Content-Length'])).decode()
                self.server.done.set()
                return self.send(b'{}')
            super().do_POST()
    with app.ThreadingHTTPServer(('127.0.0.1',0),TestHandler) as srv:
        srv.store=store
        srv.host='127.0.0.1:'+str(srv.server_port)
        srv.prefix='/test/'
        srv.done=threading.Event()
        srv.result='no result'
        thread=threading.Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        try:
            chrome=Path('C:/Program Files/Google/Chrome/Application/chrome.exe')
            browser=subprocess.Popen([str(chrome),'--headless','--disable-gpu','--disable-background-networking','--disable-sync',
                '--no-first-run','--no-default-browser-check','--user-data-dir='+str(root/'profile'),
                '--window-size=1320,840','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=0',
                'http://'+srv.host+srv.prefix],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
            try:srv.done.wait(60)
            finally:
                browser.kill();browser.wait(10)
            print(root.name,srv.result)
        finally:srv.shutdown()
    state=app.Store(root,rows,q).change()
    print('edits',len(state['edits']),state['rev'])
    assert len(state['edits'])==3 and state['rev']==5 and srv.result=='PASS'
    multi,unsure,unboxed=state['edits']
    assert 'silent' in multi['labels'].values() or len(multi['labels'])==2, multi
    assert set(unsure['labels'].values())=={'unknown'}, unsure
    assert json.loads((root/'labels.json').read_text(encoding='utf8'))==state['edits']
    with (app.D/'events.jsonl').open(encoding='utf8') as f, (app.D/'frames.jsonl').open(encoding='utf8') as ff:
        verified=apply(list(map(json.loads,f)),map(json.loads,ff),state['edits'])
    assert len(verified)>0
    print('validated',len(verified),'frames')
    joined_barker(rows,q)


def joined_barker(rows,q):
    """A dog split in two boxes: both parts bark, nobody else on the clip becomes barking."""
    with (app.D/'events.jsonl').open(encoding='utf8') as f:events=list(map(json.loads,f))
    with (app.D/'frames.jsonl').open(encoding='utf8') as f:frames=list(map(json.loads,f))
    root=here/'work'/('picker_'+uuid.uuid4().hex)
    store=app.Store(root,rows,q)
    for uid in q:
        r=rows[uid];span=r['boxes'][r['first']:r['last']+1]
        common=set.intersection(*(set(b) for b in span))
        if len(common)>=3:break
    else:raise AssertionError('no clip with three dogs')
    a,b,c=sorted(common)[:3]
    state=store.change()
    edit=store.change(dict(rev=state['rev'],id=uid,outcome='visible',dogs=[a],same=[[a,b]],first=r['first'],last=r['last']))['edits'][-1]
    assert edit['labels'][a]==edit['labels'][b]=='barking' and edit['labels'][c]=='silent',edit
    for bad in ([[a,a]],[[a]],[[a,b],[b,c]],[['zz',a]]):
        try:store.change(dict(rev=store.change()['rev'],id=uid,outcome='visible',dogs=[a],same=bad,first=r['first'],last=r['last']))
        except ValueError:continue
        raise AssertionError('accepted bad join '+str(bad))
    out=apply(events,[dict(x,tracks=[dict(t) for t in x['tracks']]) for x in frames],[edit])
    states={t['local']:t['state'] for f in out for t in f['tracks']}
    assert states[a]==states[b]=='barking' and 'barking' not in {states.get(k) for k in r['ids'] if k not in (a,b)},states
    print('joined barker ok',uid,len(out),'frames')

if __name__=='__main__':check()
