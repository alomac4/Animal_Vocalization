"""Local-only clip review. Edit labels in the browser and export a correction file."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent/'diverse'
def records(name):
    with (D/name).open(encoding='utf8') as f:
        for line in f:yield json.loads(line)

events=list(records('events.jsonl'))
matched=set(json.loads((D/'motion_balanced.json').read_text()))
frames=records('frames.jsonl')
for e in events:
    e['matched']=e['id'] in matched
    e['samples']=[]
    for n in range(31):
        row=next(frames)
        assert row['event_id']==e['id'] and row['frame']==e['reel_start']+n
        e['samples'].append([[int(t['local']),*t['bbox'],t['state'][0]] for t in row['tracks']])
    del e['sync'],e['source_pts']
assert next(frames,None) is None
page="""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Dog bark review</title>
<style>
*{box-sizing:border-box}body{font:16px system-ui;color:#182c33;background:#f0f3ef;margin:24px auto;max-width:1170px;padding:0 18px}h1{font-size:26px;margin:0 0 16px}
main{display:grid;grid-template-columns: minmax(0,2.35fr) minmax(265px,1fr);gap:20px}section{padding:16px;background:white;border-radius:14px}
.stage{position:relative;background:#102126;aspect-ratio:16/9}video,canvas{position:absolute;width:100%;height:100%;left:0;top:0}
button,select,input{font:inherit;accent-color:#006953}button,select{background:white;color:inherit;border:1px solid #aec2c0;padding:8px;border-radius:7px;cursor:pointer}
button:hover,button.primary{background:#006953;color:white}nav{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin:10px 0}#seek{width:100%}
.small{font-size:14px;line-height:1.6;color:#435c61}b{font-weight:650}#source{overflow-wrap:anywhere}#tracks label{display:flex;justify-content:space-between;align-items:center;margin:4px 0}
#hint{padding:12px;background:#fff4c8;border-radius:9px;line-height:1.5}#ruler{height:6px;background:#dde7e2;margin-top:10px}#segment{height:100%;background:#f1ad16}
@media(max-width:820px){main{display:block}section{margin:12px 0}}
</style>
<h1>Dog bark review</h1>
<nav><select id="filter"><option value="visual">Visual proposals</option><option value="model">Model suggestions</option><option value="silent_only">Silent dog only</option><option value="unknown">Caller unknown</option><option value="balanced">Balanced selection</option><option value="matched">Motion-balanced selection</option><option value="similar_motion_pairs">Similar motion</option><option value="all">All clips</option></select>
<select id="src"><option value="-1">All sources</option></select><select id="event"></select><span id="count"></span></nav>
<main><section><div class="stage"><video playsinline id="vid" src="clips.mp4" preload="auto"></video><canvas id="layer" width="1280" height="720"></canvas></div>
<div id="ruler"><div id="segment"></div></div><input type="range" min="0" max="30" value="15" id="seek">
<nav><button id="back">Previous</button><button id="left">−1 frame</button><button id="play" class="primary">Play</button><button id="right">+1 frame</button><button id="next">Next</button>
<select id="speed"><option value="1">1×</option><option selected value=".5">0.5×</option><option value=".25">0.25×</option></select>
<label><input type="checkbox" checked id="show">Boxes</label></nav>
<p class="small" id="time"></p>
<p class="small">Gold indicates a proposed caller. Cyan marks likely silence. Gray means unknown. The orange bar shows the estimated bark interval. Other barks may be audible outside it.</p>
<div id="hint"></div><p class="small" id="source"></p></section>
<section><b id="title"></b><p class="small" id="status"></p>
<div id="tracks"></div><p class="small">Choose one or more callers for this interval. Leave uncertain dogs unknown. IDs are local to the recording and can change after a cut. Edits below do not alter the displayed proposals.</p>
<select id="outcome"><option value="unresolved">Unresolved</option><option value="visible">Caller visible</option><option value="offscreen">Offscreen bark</option><option value="mixed">Visible + offscreen</option><option value="no_bark">No bark</option><option value="reject">Reject scene</option></select>
<p class="small">First and last bark frame, inclusive</p><nav><input type="number" min="1" max="31" id="first"><input type="number" min="1" max="31" id="last"></nav>
<nav><button id="save" class="primary">Save edit</button><button id="export">Export JSON</button></nav>
<div id="saved" class="small">Edits stay in this tab until exported.</div></section></main>
<script>
const $=s=>document.getElementById(s),video=$('vid'),ctx=$('layer').getContext('2d'),edits={};
const data=DATA_HERE, sources=SOURCES_HERE;
let list=[],e=null,start=0,index=0,frame=-1;
for(const s of sources)if(s.catalogue)$('src').add(new Option('V'+s.video+' · '+s.group,s.video));
function refresh(){
 const q=$('filter').value,v=+$('src').value;
 list=data.filter(x=>(v<0||v===x.video)&&(q==='all'||q===x.status||q==='balanced'&&x.balanced||q==='matched'&&x.matched||q==='similar_motion_pairs'&&x.similar_motion_pairs.length));
 $('event').replaceChildren(...list.map((x,j)=>new Option(x.id,j)));
 $('count').textContent=list.length+' clips';
 document.querySelector('main').hidden=!list.length;
 document.querySelector('main').style.display=list.length?'':'none';
 video.pause();e=null;if(list.length)choose(0)
}
function choose(j){
 index=(j+list.length)%list.length;e=list[index];$('event').value=index;start=e.reel_start/25;frame=-1;
 $('title').textContent=e.id+' · '+(index+1)+' / '+list.length;
 $('status').textContent=e.status.replace('_',' ')+' · proposed labels only';
 $('source').textContent=sources[e.video].file+' · '+(e.start/100).toFixed(2)+' – '+(e.end/100).toFixed(2)+' s';
 $('hint').textContent=e.note||'No independent visual confirmation for this clip.';
 if(e.similar_motion_pairs.length)$('hint').textContent+=' Check similar movement for dogs '+e.similar_motion_pairs.map(p=>p.join(' and ')).join(', ')+'.';
 $('outcome').value=edits[e.id]?.outcome??'unresolved';
 $('first').value=edits[e.id]?.first??(Math.floor((e.start-e.peak)/4)+16);
 $('last').value=edits[e.id]?.last??(Math.ceil((e.end-e.peak)/4)+15);
 $('segment').style.marginLeft=(60+e.start-e.peak)/1.24+'%';$('segment').style.width=(e.end-e.start)/1.24+'%';
 $('tracks').replaceChildren();
 for(const [k,id] of Object.entries(e.ids)){
   if(!e.samples.some((row,f)=>f*4+4>60+e.start-e.peak&&f*4<60+e.end-e.peak&&row.some(b=>b[0]==k)))continue;
   const l=document.createElement('label'),sel=document.createElement('select');l.textContent=k+' · '+id;sel.dataset.id=k;
   for(const s of ['unknown','barking','silent'])sel.add(new Option(s,s));
   sel.value=edits[e.id]?.labels[k]??(e.callers.includes(k)?'barking':e.silent.includes(k)?'silent':'unknown');
   l.append(sel);$('tracks').append(l)
 }
 seek(15)
}
function seek(n){video.pause();n=Math.max(0,Math.min(30,n));video.currentTime=start+(n+.1)/25;draw(n)}
function draw(n){
 frame=n;$('seek').value=n;$('time').textContent='Frame '+(n+1)+' / 31     ·     '+((n-15)*40)+' ms from peak';
 ctx.clearRect(0,0,1280,720);if(!$('show').checked)return;
 ctx.font='bold 24px system-ui';
 for(const [id,x,y,u,v,s] of e.samples[n]){
   const c=s==='b'?'#ffce39':s==='s'?'#46effa':'#c9d3d5';
   ctx.strokeStyle=c;ctx.lineWidth=s==='b'?6:2;ctx.strokeRect(2*x,2*y,2*(u-x),2*(v-y));
   ctx.fillStyle=c;ctx.fillRect(x*2,y*2,40,30);ctx.fillStyle='#14282e';ctx.fillText(id,x*2+4,y*2+24)
 }
}
function tick(){
 if(e&&!video.paused){
   let n=Math.floor((video.currentTime-start)*25+.001);
   if(n>=31){video.currentTime=start;n=0}
   if(n>=0&&n!==frame)draw(n)
 }
 requestAnimationFrame(tick)
}
$('src').onchange=$('filter').onchange=refresh;$('event').onchange=()=>choose(+$('event').value);
$('back').onclick=()=>choose(index-1);$('next').onclick=()=>choose(index+1);
$('left').onclick=()=>seek(frame-1);$('right').onclick=()=>seek(frame+1);$('seek').oninput=()=>seek(+$('seek').value);
$('show').onchange=()=>draw(frame);$('speed').onchange=()=>video.playbackRate=+$('speed').value;
$('play').onclick=()=>{if(video.paused){video.currentTime=start;video.playbackRate=+$('speed').value;video.play()}else video.pause()};
video.onpause=()=>$('play').textContent='Play';video.onplay=()=>$('play').textContent='Pause';
$('save').onclick=()=>{const labels={};for(const sel of $('tracks').querySelectorAll('select'))labels[sel.dataset.id]=sel.value;
 const first=+$('first').value,last=+$('last').value,outcome=$('outcome').value;
 const positive=Object.values(labels).includes('barking');
 if(!Number.isInteger(first)||!Number.isInteger(last)||first<1||last>31||last<first){$('saved').textContent='Check the frame range.';return}
 if(['visible','mixed'].includes(outcome)&&!positive||['no_bark','offscreen'].includes(outcome)&&positive){$('saved').textContent='Check the caller and sound labels.';return}
 edits[e.id]={id:e.id,labels,first,last,outcome,ids:e.ids};$('saved').textContent=Object.keys(edits).length+' edits held in this tab. Export to keep them.'};
$('export').onclick=()=>{const a=document.createElement('a');a.download='dog_bark_edits.json';a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.values(edits),null,2)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
video.onloadedmetadata=()=>{if(e)seek(15)};refresh();tick()
</script></html>"""
def encode(x):
    return json.dumps(x,separators=(',',':')).replace('<',r'\u003c')
(D/'review.html').write_text(page.replace('DATA_HERE',encode(events)).replace('SOURCES_HERE',encode(json.loads((D/'coverage.json').read_text(encoding='utf8')))),encoding='utf8')

