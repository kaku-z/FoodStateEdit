'use strict';
const by = id=>document.getElementById(id);
const videos = [by('a'),by('b')], surfaces = Array.from(document.querySelectorAll('canvas'));
const jump = Array.from(document.querySelectorAll('[data-f]'));
let frame=0, view='scene', mode=study.order[0], active=0, ready=false, running=false, tick=0, serial=0;
const row=()=>study.cases[active];
function draw(){
  by('current').value='f'+String(frame).padStart(2,'0');
  by('time').value=frame;
  jump.forEach(b=>b.classList.toggle('on', Number(b.dataset.f)===frame));
  if(view==='scene'||!ready)return;
  const r=row().box[view==='object'?frame:0];
  for (let i=0;i<2;i++) {
    const v=videos[i],ctx=surfaces[i].getContext('2d'),q=v.videoWidth/640;
    ctx.drawImage(v,r[0]*q,r[1]*q,(r[2]-r[0])*q,(r[3]-r[1])*q,0,0,640,480);
  }
}
function pause(){
  running=false;
  cancelAnimationFrame(tick);
  videos.forEach(v=>v.pause());
  by('play').textContent='播放';
}
function setTime(f){
  frame=Math.min(64,Math.max(0,f));
  if(ready)videos.forEach(v=>{v.currentTime=(frame+.18)/24;});
  draw();
}
function go(f){pause();setTime(f);}
function anim(){
  if (!running||!ready)return;
  const [a,b]=videos;
  if(a.ended||b.ended||a.currentTime*24>=64.98){go(0);play();return;}
  if(!b.seeking&&Math.abs(a.currentTime-b.currentTime)>1.1/24)b.currentTime=a.currentTime;
  frame=Math.min(64,Math.floor(a.currentTime*24+1e-5));
  draw();
  tick=requestAnimationFrame(anim);
}
function play(){
  if(!ready||running)return;
  if(frame===64)setTime(0);
  running=true;
  by('play').textContent='暂停';
  videos.forEach(v=>{v.playbackRate=Number(by('rate').value);v.play();});
  tick=requestAnimationFrame(anim);
}
function setView(name){
  view=name;
  document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===name)));
  document.querySelector('.grid').classList.toggle('zoom',view!=='scene');
  draw();
}
function modeButton(name){
  const btn=document.createElement('button');
  btn.type='button';
  btn.dataset.model=name;
  btn.textContent=study.models[name].name;
  btn.onclick=()=>{if(mode!==name){mode=name;load(active,true,running);}};
  by('modes').appendChild(btn);
}
function load(n,keep,autoplay){
  const request=++serial;
  pause();
  ready=false;
  by('play').disabled=true;
  active=(n+study.cases.length)%study.cases.length;
  if(!keep)frame=0;
  const r=row(), q=r.modes[mode], src=mode+'/'+r.key+'/';
  by('topic').selectedIndex=active;
  document.querySelectorAll('[data-model]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.model===mode)));
  by('photo').href='control/'+r.key+'/photo.png';
  by('target').src='control/'+r.key+'/target.png';
  by('which').textContent=r.title;
  by('physics').textContent=r.force;
  by('observation').textContent=q.note;
  by('input').textContent=study.models[mode].format;
  by('readout').textContent=q.readout;
  by('film').href=mode+'.mp4';
  by('film').textContent=study.models[mode].name+' 合辑 ↗';
  by('openstrip').href=by('still').src=src+'strip.jpg';
  draw();
  let count=0;
  videos.forEach((v,i)=>{
    v.onloadeddata=()=>{
      if(request!==serial)return;
      if(Math.abs(v.duration-65/24)>.02)throw new Error('视频时长异常 '+v.src);
      if(++count===2){
        ready=true;
        by('play').disabled=false;
        setTime(frame);
        if(autoplay)play();
      }
    };
    v.onerror=()=>{by('error').textContent='无法播放 '+v.src+'。请完整解压文件夹后打开。';};
    by(i?'right':'left').href=v.src=src+i+'.mp4';
    v.load();
  });
}
study.order.forEach(modeButton);
study.cases.forEach((r,i)=>by('topic').add(new Option(String(i+1).padStart(2,'0')+'　'+r.title,r.key)));
by('topic').onchange=()=>load(by('topic').selectedIndex,false,true);
by('next').onclick=()=>load(active+1,false,true);
by('prev').onclick=()=>load(active-1,false,true);
by('play').onclick=()=>running?go(frame):play();
by('back').onclick=()=>go(frame-1);
by('forward').onclick=()=>go(frame+1);
by('time').oninput=e=>go(+e.target.value);
by('rate').onchange=()=>videos.forEach(v=>v.playbackRate=Number(by('rate').value));
jump.forEach(b=>b.onclick=()=>go(Number(b.dataset.f)));
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>setView(b.dataset.view));
videos.forEach(v=>v.onseeked=draw);
document.onkeydown=e=>{
 if(e.target.matches('input,select,button,a')||!ready)return;
 if(['ArrowRight','ArrowLeft',' '].includes(e.key)){
  e.preventDefault();
  if(e.key===' ')by('play').click();
  else go(frame+(e.key==='ArrowRight'?1:-1));
 }
};
load(0,false,true);
