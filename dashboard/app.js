'use strict';
const $ = id => document.getElementById(id);
const names = {lower:'Lower stairs',upper:'Upper stairs',entrance:'Entrance',DemoA:'Ground steps',
 DemoB_lower:'Second-floor descent',DemoB_upper:'Second-floor landing','DemoC':'Third floor',DemoEntry:'Forecourt'};
const bands = ['VERY_DARK','DARK','MID','BRIGHT','VERY_BRIGHT'];
const fmt = (ts, options) => new Date(ts*1000).toLocaleString('en-GB',{timeZone:'Asia/Kolkata', ...options});
const clock = ts => fmt(ts,{hour:'2-digit',minute:'2-digit',second:'2-digit'});
const day = ts => fmt(ts,{day:'numeric',month:'short'});
const pretty = str => (str || 'Unknown').toLowerCase().replaceAll('_',' ').replace(/^./,x=>x.toUpperCase());
const label = id => names[id] || pretty(id);
const fixed = (num,n=3) => Number.isFinite(num) ? num.toFixed(n) : '—';
const reason = text => Object.entries(names).reduce((s,[id,name])=>s.replaceAll(id,name),text||'Unavailable');
function el(tag,cls,text) {
 const item=document.createElement(tag);
 if(cls) item.className=cls;
 if(text!=null) item.textContent=text;
 return item;
}
async function api(path){
 const response=await fetch('api/'+path,{cache:'no-store',signal:AbortSignal.timeout(10000)});
 if(!response.ok) throw Error('Unavailable');
 return response.json();
}
function energy(data) {
 const meters=['lower','upper'].map(key=>data[key]);
 const sum=field=>meters.every(m=>Number.isFinite(m?.[field]))?meters.reduce((s,m)=>s+m[field],0):null;
 const saved=sum('estimated_avoided_kwh'), used=sum('measured_kwh');
 $('saved').textContent=fixed(saved);
 $('cost').textContent=fixed(used)+' kWh measured · Both stair circuits';
 $('energy').replaceChildren();
 $('meterInfo').replaceChildren();
 meters.forEach((m,i)=>{
  const name=i?'Upper':'Lower', block=el('div');
  block.append(el('span','',name+' stairs saved'),el('b','',fixed(m?.estimated_avoided_kwh)+' kWh'));
  $('energy').append(block);
  $('meterInfo').append(el('div','',m ? name+' · '+fixed(m.on_watts,1)+' W · '+Math.floor(m.off_seconds/60)+' min off · '+fixed(m.measured_kwh)+' kWh used · '+clock(Date.parse(m.end)/1000) : name+' meter unavailable'));
 });
}
function activity(counts) {
 const hours=counts.hourly;
 $('hits').textContent=hours ? hours.reduce((a,b)=>a+b,0) : '—';
 $('starts').textContent=counts.starts??'—';
 if(!hours) return $('chart').replaceChildren();
 const max=Math.max(...hours,1), now=Number(clock(counts.asof).slice(0,2));
 const svg=(tag,attrs,text)=>{
  const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
  if(text) n.textContent=text;
  return n;
 };
 const chart=svg('svg',{viewBox:'0 0 456 132',role:'img','aria-label':'Person detections by hour since midnight'});
 hours.forEach((value,h)=>{
  const height=Math.max(3,98*value/max);
  const bar=svg('rect',{x:h*19+2,y:102-height,width:14,height,rx:3,fill:h===now?'#e9a13b':h>now?'#dfe8e1':'#227262'});
  bar.append(svg('title',{},h+':00 · '+(h>now?'Upcoming':value+' detections')));
  chart.append(bar);
  if(h%4===0)chart.append(svg('text',{x:h*19+1,y:125},String(h).padStart(2,'0')+':00'));
 });
 $('chart').replaceChildren(chart);
}
function render(d) {
 const warnings=[];
 if(!d.timestamp || d.now-d.timestamp>15) warnings.push('Controller data is stale.');
 if(!d.detector) warnings.push('Presence unavailable.');
 if(!d.ha) warnings.push('Home Assistant monitor offline. Showing controller state.');
 if(d.fault) warnings.push('Relay fault reported.');
 if(d.missing.length) warnings.push('Camera warning · '+d.missing.map(label).join(', '));
 $('alerts').hidden=!warnings.length;
 $('alerts').textContent=warnings.join(' ');
 $('health').className=warnings.length?'':'ok';
 $('health').textContent=warnings.length?'Check':'Live';
 $('date').textContent=fmt(d.now,{weekday:'long',day:'numeric',month:'long',year:'numeric'});
 $('clock').textContent=d.timestamp?clock(d.timestamp)+' IST':'Waiting for data';
 $('systems').textContent=[d.source || 'Detector offline','Sun '+fixed(d.sun,1)+'°','Solar '+fixed(d.pv,0)+' W'].join(' · ');
 energy(d.energy); activity(d.counts);
 $('present').textContent=!d.detector?'Presence unknown':d.people.length?'Occupied · '+d.people.map(label).join(', '):'No current detections';
 $('circuits').replaceChildren(...Object.entries(d.circuits).map(([id,c])=>{
  const box=el('div','panel circuit'),row=el('div','row');
  row.append(el('b','',label(id)),el('span','state '+c.state,c.state||'Unknown'));
  const timer=c.mode==='OCCUPANCY'?'Occupied':c.mode==='BUFFER'?'Exit hold':pretty(c.mode);
  box.append(row,el('p','',c.mode==='BUFFER'?'Hold expires in '+Math.ceil(c.hold)+'s':reason(c.reason)),el('div','meta',timer+(c.changed?' · Since '+clock(c.changed):'')));
  return box;
 }));
 $('meters').replaceChildren(...Object.entries(d.levels).map(([id,m])=>{
  const row=el('div','meter'),scale=el('div','bands'),name=el('div','name',label(id));
  name.append(el('small','',m.source || 'No reading'));
  bands.forEach((_,i)=>scale.append(el('i',i<=bands.indexOf(m.level)?'lit':'')));
  const values=el('div','numbers','Ambient '+fixed(m.ambient,5));
  values.append(el('small','','Raw '+fixed(m.raw,4)+' · Bright ≥ '+m.cutoff));
  row.append(name,el('span','level',m.level==='NONE'?'Missing':pretty(m.level)),scale,values);
  return row;
 }));
}
function thumb(item,fail) {
 const image=el('img');
 image.alt=label(item.circuit)+' · '+item.image;
 image.loading='lazy';
 image.onerror=fail;
 image.src='api/thumb/'+item.row+'/'+item.circuit;
 return image;
}
let lastGallery='';
async function gallery(){
 const {items}=await api('history?action=images');
 const key=items.map(x=>x.row+x.circuit).join(',');
 if(key && key===lastGallery) return;
 lastGallery=key;
 const box=$('gallery');
 const empty=()=>box.replaceChildren(el('div','panel empty','No linked images available.'));
 if(!items.length)return empty();
 box.replaceChildren(...items.map(item=>{
  const card=el('article','shot'),info=el('div','',label(item.circuit)+' · '+item.action.toUpperCase());
  info.append(el('small','',day(item.ts)+' · '+clock(item.ts)),el('small','',item.image+' · '+pretty(item.mode)));
  card.append(thumb(item,()=>{card.remove();if(!box.children.length)empty();}),info);
  return card;
 }));
}
function command(item) {
 const row=el('article','command'),when=el('time','',clock(item.ts)),why=el('div','reason',reason(item.reason));
 when.append(el('small','',day(item.ts)));
 const detail=el('details');
 detail.append(el('summary','',pretty(item.mode)+' · Camera details'));
 detail.append(el('div','','Occupied · '+(item.people.map(label).join(', ')||'None logged')));
 for(const [k,v] of Object.entries(item.levels))detail.append(el('div','',label(k)+' · '+pretty(v)));
 why.append(detail);
 row.append(when,el('div','name',label(item.circuit)),el('span','state '+item.action,item.action),why);
 if(item.image){
  const image=el('div');
  image.append(thumb(item,()=>image.replaceChildren()),el('small','',item.image));
  row.append(image);
 }
 return row;
}
let cursor=null, sequence=0;
async function historyPage(append=false){
 const seq=++sequence,log=$('log');
 $('more').hidden=true;
 if(!append)log.replaceChildren(el('div','empty','Reading commands…'));
 const params=new URLSearchParams({circuit:$('circuit').value,action:$('action').value});
 if(append)params.set('before',cursor);
 try{
  const data=await api('history?'+params);
  if(seq!==sequence)return;
  if(!append)log.replaceChildren();
  log.append(...data.items.map(command));
  if(!log.children.length)log.append(el('div','empty','No commands match these filters.'));
  cursor=data.before;
  $('more').hidden=!cursor;
 }catch{
  if(seq===sequence)log.replaceChildren(el('div','empty','Switch log unavailable. Refresh to retry.'));
 }
}
function navigate(){
 const history=location.hash==='#history';
 $('history').hidden=!history;$('overview').hidden=history;
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash===(history?'#history':'#overview')));
 if(history)historyPage();
 window.scrollTo(0,0);
}
$('more').onclick=()=>historyPage(true);
$('refresh').onclick=$('circuit').onchange=$('action').onchange=()=>historyPage();
window.onhashchange=navigate;
async function update(){
 try{if(!document.hidden)render(await api('live'));}
 catch{$('health').textContent='Offline';$('health').className='';$('alerts').hidden=false;$('alerts').textContent='Connection lost. Displayed values may be stale.';}
 setTimeout(update,3000);
}
function images(){if(!document.hidden)gallery().catch(()=>{$('gallery').textContent='Events unavailable.';lastGallery='';});}
navigate();update();images();setInterval(images,20000);
