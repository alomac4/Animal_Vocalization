from pathlib import Path
import json
d=Path(__file__).resolve().parent/'expanded'
rows=list(map(json.loads,(d/'barks_1500.jsonl').read_text().splitlines()))
metrics=list(map(json.loads,(d/'audit.jsonl').read_text().splitlines()))
for e,m in zip(rows,metrics):
    e['m']=m
    e['quality']=['soft','mid','sharp'][sum(sum(m['sharpness'])/len(m['sharpness'])>k for k in [125,330])]
notes=json.loads((d/'visual_notes.json').read_text())
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dog motion lab | Review 1500</title>
<style>
*{box-sizing:border-box}body{font:16px system-ui;background:#101a22;color:#eaf1f6;max-width:1260px;margin:28px auto;padding:0 20px}h1{font-size:27px;margin:6px 0 14px}header,nav,section{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:12px 0}small,p,summary{color:#b4c6cf;line-height:1.55}select,button,input{font:inherit;color:inherit;background:#213440;border:1px solid #466170;border-radius:7px;padding:8px;max-width:100%}button,summary{cursor:pointer}button:hover{border-color:#7fd3df}main{display:grid;grid-template-columns:minmax(0,2fr) minmax(310px,1fr);gap:20px}aside{padding:16px;background:#192935;border-radius:12px}strong{color:#ffdc68}b{color:#6ddcfc}#stage{position:relative}canvas,video{display:block;width:100%}canvas{position:absolute;inset:0;pointer-events:none}#title{font-size:18px;margin-top:0}#count{margin-left:auto}label{display:block;margin:12px 0}#note,#pick{width:100%}#msg{font-size:14px;color:#89dacb}#bar{height:6px;background:#40596a}#fill{height:100%;background:#69cfc1}#state{color:#ffc952}#jump{width:80px}@media(max-width:860px){main{display:block}}
</style>
<header><h1>Dog motion lab</h1><span id="count"></span></header>
<nav><select id="set"><option value="1500">All 1,500</option><option value="500">First 500</option><option value="250">First 250</option><option value="new">Added 1,000</option></select>
<select id="pair"><option value="">All events</option><option value="yes">Similar motion</option><option value="other">Other motion</option></select>
<select id="density"><option value="">Any density</option><option>2</option><option>3</option><option>4</option><option value="5">5+</option><option value="0">Uncounted</option></select>
<select id="angle"><option value="">All views</option><option>left</option><option>right</option><option>axial</option><option>obscured</option></select>
<select id="quality"><option value="">Any sharpness</option><option>soft</option><option>mid</option><option>sharp</option></select>
<input type="number" id="jump" min="1" max="1500" placeholder="ID"><button id="go">Go</button></nav>
<main><div><div id="stage"><video id="v" playsinline preload="auto" src="clean.mp4"></video><canvas width="640" height="360" id="c"></canvas></div><div id="bar"><div id="fill"></div></div>
<section><button id="prev">Back</button><button id="play">Play / pause</button><button id="again">Replay</button><button id="next">Next</button>
<select id="rate"><option>0.25</option><option selected>0.5</option><option>1</option></select><button id="minus">−1 frame</button><button id="plus">+1 frame</button><span id="state"></span></section>
<p id="info"></p><small>Boxes identify tracks during the sound. Each clip resets the letters. If you cannot see or hear enough to decide, keep that dog unknown. A reaction alone does not establish silence.</small>
<details><summary>Show tentative visual notes</summary><p id="evidence"></p></details></div>
<aside><select id="pick"></select><h2 id="title"></h2><p id="meta"></p>
<label><strong>Dog A</strong> <select id="A"></select></label><label><b>Dog B</b> <select id="B"></select></label>
<label>Sound <select id="sound"><option value="unknown">Unknown</option><option value="bark">Bark</option><option value="offscreen">Off-screen bark</option><option value="other">Other sound</option></select></label>
<input id="note" placeholder="Evidence or timing corrections">
<label><input type="checkbox" id="verified"> I reviewed these labels</label>
<p id="msg"></p><section><button id="save">Export JSON</button><button id="load">Import</button><input id="file" type="file" hidden></section><small>Export to keep your decisions before closing. Unknown tracks are excluded from supervised loss.</small></aside></main>
<script>
const rows=DATA,notes=NOTES,$=id=>document.getElementById(id),v=$('v'),ctx=$('c').getContext('2d')
let e,list=[],saved={},start=0,end=0
for(const r of ['A','B'])for(const [value,label] of Object.entries({unknown:'Unknown',barking:'Barking',silent:'Silent',reaction_silent:'Reacting, verified silent'}))$(r).add(new Option(label,value))
function filter(id){
 const s=$('set').value,f=$('pair').value
 list=rows.filter((x,i)=>(s==='new'?i>=500:i<+s)&&(!f||x.m.review_case===(f==='yes'))&&(!$('density').value||Math.min(5,x.m.density||0)===+$('density').value)&&(!$('angle').value||x.m.view[0]===$('angle').value)&&(!$('quality').value||x.quality===$('quality').value))
 $('pick').replaceChildren(...list.map(x=>new Option(x.id+'   /   '+(x.peak_cs/100).toFixed(2)+' s',x.id)))
 if(!list.length){v.pause();$('count').textContent='No matches';$('stage').hidden=true;document.querySelector('aside').hidden=true;e=null;return}
 $('stage').hidden=false;document.querySelector('aside').hidden=false
 choose(Math.max(0,list.findIndex(x=>x.id===id)),false)
}
function choose(j,play=true){
 if(!list.length)return
 j=Math.min(list.length-1,Math.max(0,j));e=list[j];$('pick').selectedIndex=j
 $('count').textContent=(j+1)+' / '+list.length
 start=Math.max(e.clip_start,e.reel_first_frame-8);end=Math.min(e.clip_end,e.reel_end_frame+8)
 $('title').textContent=e.id+'   /   '+(e.source==='play'?'Shelter':'Daycare')
 $('info').textContent=e.scenario+'  ·  '+(e.start_cs/100).toFixed(2)+'–'+(e.end_cs/100).toFixed(2)+' s in source'
 $('meta').textContent=(e.m.density?e.m.density+' dog detections':'Count unavailable')+'  ·  '+e.quality+'  ·  '+e.m.view[0]+(e.m.review_case?'  ·  Similar '+e.m.parallel.join(', ')+' motion':'')
 $('evidence').textContent=(notes[e.id]||[]).map(z=>'A '+z.A+' / B '+z.B+' — '+z.reason).join(' ')||'No additional notes.'
 const z=saved[e.id]||{}
 for(const k of ['A','B','sound'])$(k).value=z[k]||'unknown'
 $('B').disabled=!e.second_xyxy;$('verified').checked=!!z.verified;$('note').value=z.note||''
 statusLine();v.pause();v.currentTime=(play?start+.5:(e.reel_first_frame+e.reel_end_frame)/2)/25
 v.playbackRate=+$('rate').value;if(play)v.play().catch(()=>{})
}
function statusLine(){$('msg').textContent=Object.values(saved).filter(z=>z.verified).length+' reviewed in this tab'}
for(const k of ['A','B','note','sound','verified'])$(k).oninput=()=>{
 if(!e)return
 if(k!=='verified')$('verified').checked=false
 saved[e.id]={id:e.id,peak_cs:e.peak_cs,A:$('A').value,B:$('B').value,sound:$('sound').value,note:$('note').value,verified:$('verified').checked};statusLine()
}
function draw(){
 ctx.clearRect(0,0,640,360)
 if(e){
 let n=Math.floor(v.currentTime*25)
 if(!v.paused&&!v.seeking&&n>=end)v.currentTime=(start+.5)/25
 let j=n-e.reel_first_frame
 $('fill').style.width=Math.max(0,Math.min(100,100*(n-start)/(end-start)))+'%'
 $('state').textContent=(j>=0&&n<e.reel_end_frame?'Event':'Context')+'  '+n
 for(const [r,boxes,col] of [['A',e.box_xyxy,'#ffda47'],['B',e.second_xyxy,'#53dbff']]){
 if(!boxes?.[j])continue
 const [x,y,a,b]=boxes[j];ctx.strokeStyle=ctx.fillStyle=col;ctx.lineWidth=2;ctx.strokeRect(x,y,a-x,b-y);ctx.fillRect(x,Math.max(0,y-20),20,20);ctx.fillStyle='#101923';ctx.font='bold 15px sans-serif';ctx.fillText(r,x+4,Math.max(0,y-20)+15)
 }}
 requestAnimationFrame(draw)
}
for(const k of ['set','pair','density','quality','angle'])$(k).onchange=()=>filter(e?.id)
$('go').onclick=()=>{for(const k of ['set','pair','density','quality','angle'])$(k).selectedIndex=0;filter(rows[+$('jump').value-1]?.id)}
$('pick').onchange=()=>choose($('pick').selectedIndex)
for(const [k,delta] of [['prev',-1],['next',1],['again',0]])$(k).onclick=()=>choose($('pick').selectedIndex+delta)
$('rate').onchange=()=>v.playbackRate=+$('rate').value
$('play').onclick=()=>{if(e){if(v.paused)v.play();else v.pause()}}
v.onended=()=>choose($('pick').selectedIndex)
for(const [k,delta] of [['minus',-1],['plus',1]])$(k).onclick=()=>{v.pause();v.currentTime=(.5+Math.max(start,Math.min(end-1,Math.floor(v.currentTime*25)+delta)))/25}
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.values(saved),null,2)],{type:'application/json'}));a.download='verified-dogs.json';a.click()}
$('load').onclick=()=>$('file').click()
$('file').onchange=async ev=>{try{const z=JSON.parse(await ev.target.files[0].text());if(!z.every(x=>rows.some(y=>x.id===y.id&&x.peak_cs===y.peak_cs)))throw Error();for(const x of z)saved[x.id]=x;filter(e?.id)}catch{$('msg').textContent='Incompatible decisions'}}
v.onloadedmetadata=()=>filter('B570');if(v.readyState)filter('B570');draw()
</script></html>"""
(d/'review.html').write_text(page.replace('rows=DATA','rows='+json.dumps(rows)).replace('notes=NOTES','notes='+json.dumps(notes)),encoding='utf8')
