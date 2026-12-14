'use strict';
const $=id=>document.getElementById(id);
const player=[$('left'),$('right')], data=report.cases;
let frame=0,index=0,which='ltx',running=false,zoom=false,ready=false;
const makeButton=(text,fn,at)=>{
  const b=document.createElement('button');b.textContent=text;b.onclick=fn;at.append(b);return b;
};
const modeButtons=Object.entries(report.modes).map(([key,word])=>{
  const b=makeButton(word,()=>{if(which!==key){which=key;load(index,frame,running)}},$('modes'));
  b.dataset.mode=key;return b;
});
const moments=[[0,'原图'],[18,'接近'],[26,'接触'],[30,'夹稳'],[42,'离盘'],[52,'抬升'],[64,'末帧']];
const buttons=moments.map(([f,name])=>makeButton(name+' · '+f,()=>seek(f),$('events')));
function plot(r){
  const [a,b]=r.curves[which],svg=$('trend');
  $('support').textContent=r.count+' 对原图细节 · 30–64 帧';
  const u=(i)=>46+i*28.5,y=(v)=>8+55*(1-v);
  const path=(a,color)=>'<polyline fill="none" stroke="'+color+'" stroke-width="2.7" stroke-linejoin="round" points="'+a.map((v,i)=>u(i)+','+y(v)).join(' ')+'"/>';
  svg.innerHTML=[1,.5,0,-.5,-1].map(v=>'<path d="M46 '+y(v)+'h969" stroke="#dce5e4"/><text x="2" y="'+(y(v)+5)+'">'+v+'</text>').join('')+
     [30,35,40,45,50,55,60,64].map(f=>'<text x="'+u(f-30)+'" y="140" text-anchor="middle">'+f+'</text>').join('')+
     path(a,'#829092')+path(b,'#008266')+'<path id="cursor" stroke="#c56826" stroke-width="2"/>';
  svg.onclick=e=>seek(Math.round(30+(e.offsetX*1040/svg.clientWidth-46)/28.5));
}
function readout(f){
  const pair=data[index].curves[which],n=f-30;
  const x=46+n*28.5;
  $('cursor').setAttribute('d',n<0?'':'M'+x+' 0v122');
  $('values').textContent=n<0?'准备期间不计分':('第 '+f+' 帧    '+pair[0][n].toFixed(3)+'   →   '+pair[1][n].toFixed(3));
}
function show(f){
  frame=Math.min(64,Math.max(0,f));
  $('time').value=frame;
  readout(frame);
  $('frame').textContent=String(frame).padStart(2,'0')+' / 64';
  buttons.forEach((b,j)=>b.classList.toggle('chosen',moments[j][0]===frame));
  const [x,y,width]=data[index].box[frame], s=640/width;
  for(const v of player)v.style.transform=zoom?'scale('+s+') translate('+(-x/640*100)+'%,'+(-y/480*100)+'%)':'none';
}
function stop(){
  running=false;
  player.forEach(v=>v.pause());
  $('play').textContent='播放';
}
function seek(f){
  stop();show(f);
  if(ready)for(const v of player)v.currentTime=(frame+.06)/24;
}
function play(){
  if(!ready)return;
  if(frame===64)seek(0);
  for(const v of player){v.playbackRate=Number($('speed').value);v.play()}
  running=true;$('play').textContent='暂停';
}
function tick(){
  if(ready&&running){
    const [l,r]=player;
    if(l.ended||r.ended){for(const v of player){v.currentTime=0;v.play()}}
    else if(!l.seeking&&!r.seeking&&Math.abs(l.currentTime-r.currentTime)>.061)r.currentTime=l.currentTime;
    show(Math.floor(24*l.currentTime+.001));
  }
  requestAnimationFrame(tick);
}
function load(id,f=0,auto=true){
  ready=false;stop();index=(id+data.length)%data.length;
  const row=data[index];
  plot(row);
  $('scene').value=index;
  $('photo').src=row.photo;
  $('caption').textContent=row.notes[which];
  $('angle').textContent='手腕补偿 '+row.deg.toFixed(1)+'°';
  $('grip').textContent=row.force;
  $('grip').className=row.excess?'alert':'';
  modeButtons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===which)));
  [...$('rows').children].forEach((r,j)=>r.classList.toggle('current',j===index));
  $('status').textContent='正在读取两段视频…';
  show(f);
  player.forEach((v,j)=>{
    v.onerror=()=>{$('status').textContent='视频读取失败。请确认完整解压后重新打开，或使用上方原文件链接。';stop()};
    v.onloadeddata=()=>{
      if(!ready&&player.every(x=>x.readyState>=2)){
        ready=true;$('status').textContent='';seek(frame);if(auto)play();
      }
    };
    v.src=row.media[which][j];$('file'+j).href=v.src;v.load();
  });
}
$('zoom').onclick=()=>{
  zoom=!zoom;
  $('zoom').textContent=zoom?'回看全景':'局部放大';
  $('zoom').setAttribute('aria-pressed',String(zoom));show(frame);
};
$('speed').onchange=()=>player.forEach(v=>v.playbackRate=Number($('speed').value));
$('time').oninput=e=>seek(+e.target.value);
$('play').onclick=()=>running?seek(frame):play();
$('ahead').onclick=()=>seek(frame+1);$('back').onclick=()=>seek(frame-1);
$('next').onclick=()=>load(index+1);$('prev').onclick=()=>load(index-1);
$('scene').onchange=e=>load(+e.target.value);
window.onkeydown=e=>{
  if(/^(SELECT|INPUT|BUTTON|A)$/.test(e.target.tagName))return;
  if(['ArrowRight','ArrowLeft',' '].includes(e.key)){
    e.preventDefault();
    if(e.key===' ')$('play').click();else seek(frame+(e.key==='ArrowLeft'?-1:1));
  }
};
const th=$('thead').insertRow();
for(const label of ['食物与动作',...report.columns.map(v=>v.title)]){
  let c=document.createElement('th');c.textContent=label;th.append(c)
}
function labelPair(a,b,def){
  const write=x=>def.percent?(x*100).toFixed(1)+'%':x.toFixed(def.precision);
  return write(a)+' → '+write(b);
}
for(const [id,r] of data.entries()){
  $('scene').add(new Option(String(id+1).padStart(2,'0')+'   '+r.title,id));
  const tr=$('rows').insertRow();
  makeButton(r.title,()=>{load(id,64,false);$('player').scrollIntoView()},tr.insertCell()).className='link';
  r.pairs.forEach(([a,b],j)=>{
    const cell=tr.insertCell();
    const c=report.columns[j];cell.textContent=labelPair(a,b,c);
    if(j>2&&Math.abs(a-b)>=.001)cell.className=b>a?'gain':'loss';
  });
}
report.columns.forEach((c,j)=>{
  const v=[0,1].map(k=>data.reduce((s,r)=>s+r.pairs[j][k],0)/data.length);
  const el=document.createElement('div');el.textContent=c.title+' · 均值';
  const t=document.createElement('strong');t.textContent=labelPair(...v,c);el.append(t);$('totals').append(el);
});
$('limits').textContent=report.limits;
load(0);requestAnimationFrame(tick);
