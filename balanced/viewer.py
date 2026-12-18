from pathlib import Path
import json
root=Path(__file__).parent
events=[json.loads(line) for line in (root/'barks_500.jsonl').read_text().splitlines()]
page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Dog caller review</title>
<style>
*{box-sizing:border-box}body{color:#e9f2fa;background:#111b23;font:15px system-ui;margin:2vh auto;max-width:1160px;padding:12px}
header,nav,section{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:10px 0}header{justify-content:space-between}h1{font-size:23px;margin:0}
main{display:grid;grid-template-columns:minmax(0,2.4fr) minmax(250px,1fr);gap:20px}aside{padding:16px;background:#1a2934;border-radius:12px}
button,select,input{font:inherit;background:#273945;color:inherit;padding:8px;border:1px solid #476173;border-radius:7px}
button{cursor:pointer}button:hover,button.active{color:#121b24;background:#f5d54b}video{width:100%;background:#080e13;border-radius:8px}
small,p,footer{color:#b7cad5;line-height:1.5}strong{color:#ffdb46}b{color:#76e1fc}h2{font-size:17px}
input[type=number]{width:75px}#pick{max-width:100%}#stats{margin-left:auto}#status{min-height:2em}#note{width:100%}
@media(max-width:820px){main{display:block}}
</style>
<header><h1>Dog caller review</h1><nav><select id="set" aria-label="Dataset"><option value="500">500 events</option><option value="250">First 250</option></select><select id="scene" aria-label="Scenario"><option value="">All scenarios</option></select><select id="method" aria-label="Evidence"><option value="">All evidence</option><option value="visual_review">Visual proposals</option><option value="sync_proposal">Unresolved</option></select></nav></header>
<main><div><video id="v" controls playsinline preload="auto" src="preview.mp4"></video>
<section><button id="prev">← Back</button><button id="replay">Replay</button><button id="next">Next →</button>
<select id="speed" aria-label="Speed"><option>0.25</option><option selected>0.5</option><option>1</option></select>×
<label><input type=checkbox id="loop" checked>Loop</label><span id="stats"></span></section>
<section><button id="minus">−1 frame</button><button id="plus">+1 frame</button><span id="now"></span></section>
<p><strong>Yellow</strong> marks a possible caller during the estimated bark. <b>Blue</b> tracks another visible dog in the shelter recording. Either dog, both, another dog or an unseen dog could be barking.</p>
</div><aside>
<select id="pick" aria-label="Bark"></select><h2 id="title"></h2><p id="info"></p>
<h2>Who barked?</h2>
<section id="choices"><button>Yellow</button><button>Blue</button><button>Both</button><button>Other dog</button><button>Unknown</button><button>No bark</button></section>
<p id="status"></p>
<input id="note" placeholder="Notes or timing corrections" aria-label="Notes">
<section><button id="reset">Clear decision</button></section>
<h2>Review file</h2><section><button id="save">Export JSON</button><button id="load">Import JSON</button><input type=file hidden id="file" accept=".json"></section>
<small>Export before closing this tab. Decisions stay separate from the proposed labels.</small></aside></main>
<footer>Times refer to the original recordings. A frame in this reel lasts 40 ms. Use the marks below the footage to distinguish nearby calls.</footer>
<script>
const rows=DATA, $=k=>document.getElementById(k),v=$('v'),pick=$('pick')
let choices={}, filtered=[],e=null, start=0,stop=0
for(const s of [...new Set(rows.map(z=>z.scenario))].sort())$('scene').add(new Option(s,s))
function mark(){
 const r=choices[e.id]||{}
 for(const b of $('choices').children){
 b.disabled=!e.second_xyxy&&['Both','Blue'].includes(b.textContent)
 b.classList.toggle('active',b.textContent===r.decision)
 }
 $('status').textContent=(r.decision||'Unreviewed')+' · '+Object.values(choices).filter(z=>z.decision).length+' decisions saved in this tab'
 $('note').value=r.note||''
}
function select(j,play=true){
 j=Math.max(0,Math.min(filtered.length-1,j))
 e=filtered[j]
 pick.selectedIndex=j
 start=Math.max(e.clip_start,e.reel_first_frame-6)/25
 stop=Math.min(e.clip_end,e.reel_end_frame+6)/25
 $('stats').textContent=(j+1)+' / '+filtered.length
 $('title').textContent=e.source==='daycare'?'Doggy Daycare TV':'Dogs Playing for 7 Hours'
 $('info').textContent=(e.start_cs/100).toFixed(2)+' – '+(e.end_cs/100).toFixed(2)+' s · '+(e.method==='visual_review'?'Visual proposal':'Unresolved model suggestion')
 v.pause()
 v.currentTime=play?start:(e.reel_first_frame+e.reel_end_frame)/50
 v.playbackRate=+$('speed').value
 if(play)v.play().catch(()=>{})
 mark()
}
function filter(id){
 const sub=rows.slice(0,+$('set').value).filter(z=>!$('scene').value||z.scenario===$('scene').value)
 filtered=sub.filter(z=>!$('method').value||z.method===$('method').value)
 if(!filtered.length){$('method').value='';filtered=sub}
 pick.replaceChildren(...filtered.map((z,j)=>new Option(z.id+'  /  '+z.scenario+'  /  '+(z.peak_cs/100).toFixed(2),j)))
 select(filtered.findIndex(z=>z.id===id),false)
}
for(const k of ['scene','set','method'])$(k).onchange=()=>filter(e?.id)
v.onloadedmetadata=()=>filter('B069')
if(v.readyState)filter('B069')
function tick(){
 if(e){
 if(!v.paused&&!v.seeking&&v.currentTime>=stop){if($('loop').checked)v.currentTime=start;else v.pause()}
 $('now').textContent='Reel frame '+Math.floor(v.currentTime*25)
 }
 requestAnimationFrame(tick)
}
tick()
v.onended=()=>{if($('loop').checked)select(pick.selectedIndex)}
$('speed').onchange=()=>v.playbackRate=+$('speed').value
pick.onchange=()=>select(pick.selectedIndex)
$('replay').onclick=()=>select(pick.selectedIndex)
$('next').onclick=()=>select(pick.selectedIndex+1)
$('prev').onclick=()=>select(pick.selectedIndex-1)
for(const [key,d] of [['minus',-1],['plus',1]])$(key).onclick=()=>{v.pause();v.currentTime=Math.min(stop-.02,Math.max(start+.02,(Math.floor(v.currentTime*25)+d+.5)/25))}
for(const b of $('choices').children)b.onclick=()=>{choices[e.id]={decision:b.textContent,note:$('note').value};mark()}
$('note').oninput=()=>{choices[e.id]={...choices[e.id],note:$('note').value}}
$('reset').onclick=()=>{delete choices[e.id];mark()}
$('save').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(rows.map(z=>({id:z.id,source:z.source,peak_cs:z.peak_cs,...choices[z.id]})),null,2)],{type:'application/json'}))
 a.download='caller-decisions.json';a.click()
}
$('load').onclick=()=>$('file').click()
$('file').onchange=async ev=>{
 try{
 const records=JSON.parse(await ev.target.files[0].text())
 if(records.length!==500||!records.every((z,j)=>rows[j].id===z.id&&rows[j].source===z.source&&rows[j].peak_cs===z.peak_cs))throw Error()
 for(const z of records)if(z.note||z.decision)choices[z.id]=z
 mark()
 }catch{$('status').textContent='Choose a matching review export.'}
}
</script></html>"""
(root/'review.html').write_text(page.replace('rows=DATA','rows='+json.dumps(events)),encoding='utf8')
