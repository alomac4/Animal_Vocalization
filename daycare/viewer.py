from pathlib import Path
import json,cv2,numpy as np
root=Path(__file__).parent
events=[json.loads(r) for r in (root/'events.jsonl').read_text().splitlines()]
assert len(events)==len(set(e['peak_cs'] for e in events))==250
for e in events:
    assert e['first_frame']==e['start_sample']//1470
    assert e['end_frame']==(e['end_sample']+1469)//1470
    assert e['reel_end_frame']-e['reel_first_frame']==len(e['head_xyxy'])
print(sum(len(e['head_xyxy']) for e in events),sum(e['dog'].startswith('swimmer') for e in events))
cap=cv2.VideoCapture(str(root/'preview.mp4'))
grid=[]
for e in [events[j] for j in (0,25,60,95,109,114,125,160,200,249)]:
    cap.set(1,(e['reel_first_frame']+e['reel_end_frame'])//2)
    grid.append(cv2.resize(cap.read()[1],(384,247),interpolation=cv2.INTER_AREA))
cv2.imwrite(str(root/'work/verify.jpg'),np.vstack([np.hstack(grid[j:j+2]) for j in range(0,10,2)]))
html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Daycare | Caller review</title>
<style>
body{background:#101923;color:#f1f4f8;font:16px system-ui;max-width:970px;margin:3vh auto;padding:0 2vw}
h1{font-size:24px;margin:0}header,section{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}
header{justify-content:space-between}button,select{background:#253547;color:white;border:1px solid #455669;padding:9px;border-radius:7px;font:inherit}
button:hover,button.on{background:#ffe45d;color:#131b20;cursor:pointer}video{width:100%;max-height:60vh;background:black}
small,p{color:#b4c3d5}#stats{margin-left:auto}strong{color:#ffe45d}
</style>
<header><h1>Daycare &nbsp; / &nbsp; Caller review</h1><select id="pick" aria-label="Bark"></select></header>
<video id="film" controls playsinline preload="auto" src="preview.mp4"></video>
<section><button id="prev">← Previous</button><button id="again">Replay</button><button id="next">Next →</button>
<select id="speed" aria-label="Speed"><option>0.25</option><option selected>0.5</option><option>1</option></select>×
<label><input type=checkbox id="loop" checked> Loop</label><strong id="time"></strong></section>
<section id="review"><button>Accept</button><button>Wrong dog</button><button>Timing</button><button>Overlap</button><button>Unclear</button><button>Skip</button><small id="stats"></small></section>
<section><button id="save">Export decisions</button><small>Decisions stay in this tab until exported.</small></section>
<p>The yellow box follows the proposed caller during the estimated bark. Check the other dogs, mouth movement and timing. A voice without a box remains unidentified. Use the arrow keys to change events.</p>
<script>
const data=DATASET, $=s=>document.getElementById(s), v=$('film'), picks=$('pick'), notes={}
let i=0,stop=0,start=0
data.forEach((e,j)=>picks.add(new Option(e.id+'    '+(e.peak_cs/100).toFixed(2)+' s    '+e.dog,j)))
function mark(){
 for(const b of $('review').querySelectorAll('button')) b.classList.toggle('on',notes[data[i].id]===b.textContent)
 $('stats').textContent=Object.keys(notes).length+' of '+data.length+' reviewed'
}
function select(j,play=true){
 i=Math.max(0,Math.min(data.length-1,j))
 const e=data[i]
 picks.selectedIndex=i
 start=Math.max(e.clip_start,e.reel_first_frame-9)/30
 stop=Math.min(e.clip_end,e.reel_end_frame+9)/30
 $('time').textContent=(e.start_sample/44100).toFixed(2)+' – '+(e.end_sample/44100).toFixed(2)+' s'
 v.currentTime=play?start:(e.reel_first_frame+e.reel_end_frame)/60
 v.playbackRate=+$('speed').value
 if(play)v.play()
 mark()
}
v.onloadedmetadata=()=>select(0,false)
if(v.readyState)select(0,false)
function tick(){
 if(!v.paused&&!v.seeking&&v.currentTime>=stop){
  if($('loop').checked)v.currentTime=start
  else v.pause()
 }
 requestAnimationFrame(tick)
}
tick()
v.onended=()=>{if($('loop').checked)select(i)}
$('speed').onchange=()=>v.playbackRate=+$('speed').value
picks.onchange=()=>select(picks.selectedIndex)
$('again').onclick=()=>select(i)
$('next').onclick=()=>select(i+1)
$('prev').onclick=()=>select(i-1)
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();select(i+(e.key==='ArrowLeft'?-1:1))}}
for(const b of $('review').querySelectorAll('button'))b.onclick=()=>{
 const key=data[i].id
 if(b.textContent==='Skip')delete notes[key]
 else notes[key]=b.textContent
 mark()
}
$('save').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data.map(e=>({...e,decision:notes[e.id]||'unreviewed'})),null,2)],{type:'application/json'}))
 a.download='daycare-decisions.json'
 a.click()
}
</script></html>"""
(root/'review.html').write_text(html.replace('DATASET',json.dumps(events)),encoding='utf8')
