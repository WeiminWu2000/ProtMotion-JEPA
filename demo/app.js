'use strict';
const $=id=>document.getElementById(id), view=$('view'), slider=$('slider');
const labels={B:'B · Temporal',C:'C · + JEPA',persistence:'Persistence',velocity:'Velocity'};
const descriptions={
 B:'The temporal model predicts a displacement from eight observed structures.',
 C:'The same model also learned to predict future ESM-IF1 features during training.',
 persistence:'Keep every Cα at its last observed position.',
 velocity:'Extend each Cα displacement over seven intervals by another ten intervals.'
};
const blue='#205aea', green='#118645', gray='#8998a6', teal='#008681', amber='#df8d15';
const domain=i=>i>=121&&i<159?amber:i>=29&&i<59?teal:gray;
const decode=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const center=(x,color)=>{
 let c=[0,0,0],n=0;
 for(let i=0;i<214;i++)if(!color||domain(i)===color){
   n++;for(let j=0;j<3;j++)c[j]+=x[3*i+j];
 }
 return c.map(v=>v/n);
};
function distance(x){
 const a=center(x,amber),b=center(x,gray);
 return Math.hypot(...a.map((v,i)=>v-b[i]));
}
let method='C', pathData, frames, current, origin, forecast, answer, focus;
let shown=false, step=7, timer=null, yaw=-.5,pitch=.25,zoom=1,drag=null;
function canvas(el){
 const w=el.clientWidth,h=el.clientHeight,d=Math.min(2,devicePixelRatio);
 el.width=Math.round(w*d);el.height=Math.round(h*d);
 const ctx=el.getContext('2d');ctx.scale(d,d);
 return [ctx,w,h];
}
function render(){
 const [ctx,w,h]=canvas(view),scale=Math.min(w,h)/65*zoom;
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const lines=[];
 function add(trace,color,radius,opacity){
  let prev;
  for(let i=0;i<214;i++){
   const x=trace[3*i]-focus[0],y=trace[3*i+1]-focus[1],z=trace[3*i+2]-focus[2];
   const z1=cy*z-sy*x,depth=sp*y+cp*z1;
   const pt=[w/2+scale*(cy*x+sy*z),h/2-scale*(cp*y-sp*z1),depth];
   if(prev)lines.push({a:prev,b:pt,z:(depth+prev[2])/2,color:color||domain(i),radius,opacity});
   prev=pt;
  }
 }
 add(frames[step],null,1.04,step===7?.77:1);
 if(step===7){add(forecast,blue,.53,.96);if(shown)add(answer,green,.43,.97);}
 ctx.lineCap='round';
 for(const l of lines.sort((a,b)=>a.z-b.z)){
  const {a,b,color,radius,opacity}=l;
  const width=Math.max(1.7,scale*radius),dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy)||1;
  const u=dy/len*width/2,v=-dx/len*width/2;
  const g=ctx.createLinearGradient(a[0]-u,a[1]-v,a[0]+u,a[1]+v);
  g.addColorStop(0,color);g.addColorStop(.68,color);g.addColorStop(.86,color+'b0');g.addColorStop(1,color);
  ctx.globalAlpha=opacity*Math.max(.58,Math.min(1,.86+l.z/105));
  ctx.strokeStyle=g;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...a.slice(0,2));ctx.lineTo(...b.slice(0,2));ctx.stroke();
 }
}
function inset(){
 const [c,w,h]=canvas($('chart')),ds=frames.map(distance);
 const values=[...ds,distance(forecast)];
 if(shown)values.push(distance(answer));
 const lo=Math.floor(Math.min(...values)-.1),hi=Math.ceil(Math.max(...values)+.1);
 const X=i=>39+(w-58)*i/17,Y=d=>h-27-(h-42)*(d-lo)/(hi-lo);
 c.font='12px system-ui';c.fillStyle='#4b6572';c.textAlign='right';
 for(let d of [lo,(hi+lo)/2,hi]){
  c.fillText(d.toFixed(1),32,Y(d)+4);c.fillStyle='#e2e8ec';c.fillRect(37,Y(d),w-49,1);c.fillStyle='#4b6572';
 }
 c.textAlign='center';
 for(const i of [0,7,17])c.fillText(origin+i-7,X(i),h-6);
 c.fillText('Frame',X(12),h-6);
 function dot(i,d,color){c.fillStyle=color;c.beginPath();c.arc(X(i),Y(d),4,0,Math.PI*2);c.fill();}
 ds.slice(0,step+1).forEach((d,i)=>dot(i,d,'#506773'));
 if(step===7){dot(17,values[8],blue);if(shown)dot(17,values[9],green);}
}
function refresh(){
 $('stamp').textContent=step===7?'Observed '+origin+'  ·  Forecast '+(origin+10):'Observed '+(origin-7+step)+'  ·  '+(step+1)+' / 8';
 $('origin').textContent='t = '+origin+'  →  '+(origin+10);
 $('count').textContent=(+slider.value+1)+' / '+pathData.t.length;
 $('play').textContent=timer?'Pause':step<7?'Resume':'Play history';
 $('reveal').textContent=shown?'Hide simulation':'Reveal simulation';
 $('trueLabel').style.opacity=shown?'1':'.55';
 $('error').textContent='Window RMSD hidden';
 if(shown){
  let sum=0;for(let i=0;i<642;i++)sum+=(forecast[i]-answer[i])**2;
  $('error').textContent='Window Cα RMSD  '+Math.sqrt(sum/214).toFixed(4)+' Å';
 }
 $('description').textContent=descriptions[method];
 document.querySelectorAll('[data-m]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.m===method));
 render();inset();
}
function stop(){clearInterval(timer);timer=null;}
function choose(){
 stop();step=7;
 const i=+slider.value;
 origin=pathData.t[i];
 frames=Array.from({length:8},(_,j)=>current.history.subarray((8*i+j)*642,(8*i+j+1)*642));
 focus=center(frames[7]);
 forecast=method==='persistence'?frames[7]:method==='velocity'?frames[7].map((x,j)=>Math.fround(x+Math.fround(Math.fround(10/7)*Math.fround(x-frames[0][j])))):current[method].subarray(i*642,(i+1)*642);
 answer=current.truth.subarray(i*642,(i+1)*642);
 refresh();
}
function loadPath(){
 pathData=study.paths[+$('path').value];
 current=Object.fromEntries(['history','B','C','truth'].map(k=>[k,decode(pathData[k])]));
 slider.max=pathData.t.length-1;slider.value=Math.floor(pathData.t.length/2);shown=false;choose();
}
study.paths.forEach((p,i)=>$('path').add(new Option(p.id.split('_')[0],i)));
$('path').onchange=loadPath;
slider.oninput=()=>{shown=false;choose();};
document.querySelectorAll('[data-m]').forEach(el=>el.onclick=()=>{method=el.dataset.m;choose();});
$('play').onclick=()=>{
 if(timer){stop();refresh();return;}
 shown=false;if(step===7)step=0;
 timer=setInterval(()=>{if(++step===7)stop();refresh();},matchMedia('(prefers-reduced-motion: reduce)').matches?850:425);refresh();
};
$('reveal').onclick=()=>{stop();step=7;shown=!shown;refresh();};
$('reset').onclick=()=>{yaw=-.5;pitch=.25;zoom=1;render();};
view.onpointerdown=e=>{view.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];};
view.onpointermove=e=>{if(drag){yaw+=(e.clientX-drag[0])*.012;pitch+=(e.clientY-drag[1])*.012;drag=[e.clientX,e.clientY];render();}};
view.onlostpointercapture=view.onpointercancel=view.onpointerup=()=>drag=null;
view.onwheel=e=>{e.preventDefault();zoom=Math.min(3,Math.max(.55,zoom*Math.exp(-e.deltaY*.001)));render();};
view.onkeydown=e=>{if(e.key.startsWith('Arrow')){e.preventDefault();yaw+=.1*((e.key==='ArrowRight')-(e.key==='ArrowLeft'));pitch+=.1*((e.key==='ArrowDown')-(e.key==='ArrowUp'));render();}};
window.onresize=()=>{render();inset();};
const m=study.metrics;
for(const key of ['persistence','velocity','B','C']){
 const s=m.scores[key],row=$('scores').insertRow();
 for(const text of [labels[key],s.rmsd_A.toFixed(4)+' Å',s.lid_A.toFixed(4)+' Å',(100*s.outside_fraction).toFixed(2)+'%'])row.insertCell().textContent=text;
}
$('effect').textContent='B − C = '+m.mean_A.toFixed(5)+' Å. 95% path interval ['+m.conditional95_A.map(x=>x.toFixed(5)).join(', ')+'] Å. Temporal tuning alone scored slightly better.';
loadPath();
