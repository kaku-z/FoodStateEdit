"use strict";
const el = id => document.getElementById(id);
const films = [el("left"),el("right")], links=[el("leftLink"),el("rightLink")];
const menu=el("sample"),speed=el("speed"),slider=el("cursor"),play=el("play");
const labels={ltx:"LTX-2.5",vace:"VACE 1.3B",geometry:"三维控制"};
const buttons={}, framesPerSecond=24, last=64;
const canvas=Array.from(document.querySelectorAll(".pane canvas"));
const readouts=Array.from(document.querySelectorAll(".rms"));
const cases=new Map(report.cases.map(r=>[r.key,r]));
let zoom=false,trace=false;
function draw(f) {
  const item=cases.get(menu.value);
  const [x,y,w]=item.box[f], scale=zoom?640/w:1;
  const transform=zoom?"scale("+scale+") translate("+(-x/6.4)+"%,"+(-y/4.8)+"%)":"none";
  for (let i=0;i<2;i++) {
    const c=canvas[i];
    films[i].style.transform=transform;
    c.hidden=readouts[i].hidden=!trace;
    if(!trace) continue;
    c.style.transform=transform;
    const ctx=c.getContext("2d");
    ctx.setTransform(2,0,0,2,0,0);
    ctx.clearRect(0,0,640,480);
    const weight=1/scale;
    const arm=rays[item.key].sides[i];
    readouts[i].textContent="分离 "+arm.rms[f].toFixed(2)+" px";
    for(const [x0,y0,x1,y1] of arm.lines[f]){
      ctx.beginPath();
      ctx.moveTo(x0,y0);
      ctx.lineTo(x1,y1);
      ctx.strokeStyle="#082324d9";ctx.lineWidth=3.6*weight;ctx.stroke();
      ctx.strokeStyle="#fffff5";ctx.lineWidth=1.6*weight;ctx.stroke();
      for(const [u,v,color] of [[x1,y1,"#ffbc35"],[x0,y0,"#1bddec"]]){
        ctx.beginPath();
        ctx.arc(u,v,2.7*weight,0,Math.PI*2);
        ctx.fillStyle=color;
        ctx.fill();
        ctx.strokeStyle="#0c302f";ctx.lineWidth=weight;ctx.stroke();
      }
    }
  }
}
function switches(){
  for(const [name,state] of [["zoom",zoom],["trace",trace]]) {
    el(name).classList.toggle("active",state);
    el(name).setAttribute("aria-pressed",String(state));
  }
  el("zoom").textContent=zoom?"看全图":"放大食物";
  el("trace").textContent=trace?"隐藏分离线":"看深度分离线";
  el("key").hidden=!trace;
  draw(wanted);
}
el("zoom").onclick=()=>{zoom=!zoom;switches();};
el("trace").onclick=()=>{trace=!trace;switches();};
let mode="ltx", epoch=0, running=false, wanted=0, cycle=0;
function pointer(f) {
  wanted=f;
  draw(f);
  slider.value=String(f);
  el("frame").value="f"+String(f).padStart(2,"0")+" / 64";
  document.querySelectorAll("[data-frame]").forEach(x=>x.classList.toggle("active",f===Number(x.dataset.frame)));
}
function stop() {
  cycle++;
  running=false;
  films.forEach(v=>v.pause());
  play.textContent="播放";
}
function to(f) {
  stop();
  const n=Math.min(last,Math.max(0,Math.round(f)));
  pointer(n);
  films.forEach(v=>{ if(v.readyState>=1) v.currentTime=(n+.1)/framesPerSecond; });
}
function failure(message) {
  stop();
  el("state").textContent="请在解压后的目录里用 Edge 或 Chrome 打开本页。"+message;
  el("state").style.padding="8px 15px";
}
function start() {
  if (running) {to(wanted);return;}
  if (play.disabled) return;
  if (wanted===last) to(0);
  const token=epoch, attempt=++cycle;
  running=true;
  play.textContent="暂停";
  Promise.all(films.map(v=>{v.muted=true;v.playbackRate=Number(speed.value);return v.play();})).then(()=>{
    function step(){
      if(token!==epoch || attempt!==cycle || !running) return;
      const [a,b]=films;
      if (a.ended||b.ended||a.currentTime>=(last+.92)/framesPerSecond) {to(0);start();return;}
      if (Math.abs(a.currentTime-b.currentTime)>1.25/framesPerSecond&&!b.seeking) b.currentTime=a.currentTime;
      const now=Math.min(last,Math.floor(a.currentTime*framesPerSecond+.0001));
      if(now!==wanted) pointer(now);
      requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }).catch(error=>{if(token===epoch && attempt===cycle && running)failure(error.message);});
}
function show(keepFrame,auto) {
  stop();
  const token=++epoch, item=report.cases.find(c=>c.key===menu.value);
  el("state").textContent="";
  el("state").style.padding="0";
  Object.keys(buttons).forEach(k=>{buttons[k].classList.toggle("active",k===mode);buttons[k].setAttribute("aria-pressed",String(k===mode));});
  el("stills").href="panels/"+item.key+".jpg";
  el("photoLink").href=el("photo").src="ray/"+item.photo;
  el("tag").textContent=mode==="geometry"?"几何记录 · "+item.title:"AI 画面观察 · "+item.title;
  el("why").textContent=item.notes[mode];
  el("constraint").textContent="额外转角 "+item.deg.toFixed(1)+"°　"+item.force;
  el("constraint").style.color=item.excess?"var(--rust)":"var(--muted)";
  if(!keepFrame) pointer(auto?0:50);
  let ready=0;
  play.disabled=true;
  films.forEach((v,i)=>{
    const url="ray/"+item.media[mode][i];
    links[i].href=url;
    v.onerror=()=>failure("无法加载 "+url);
    v.onloadeddata=()=>{
      if(token!==epoch || v.currentSrc!==links[i].href) return;
      if(Math.abs(v.duration-65/24)>.025) {failure("视频帧数与页面不一致。");return;}
      v.onloadeddata=null;
      if(++ready===2) {
        play.disabled=false;
        to(wanted);
        if(auto)start();
      }
    };
    v.src=url;
    v.load();
  });
}
for(const k of Object.keys(report.modes)){
  const b=document.createElement("button");
  buttons[k]=b;
  b.textContent=labels[k];
  b.onclick=()=>{mode=k;show(true,running);};
  el("modes").append(b);
}
report.cases.forEach(c=>menu.add(new Option(c.title,c.key)));
menu.value="pineapple_fork";
menu.onchange=()=>show(false,running);
el("next").onclick=()=>{menu.selectedIndex=(menu.selectedIndex+1)%menu.length;show(false,running);};
document.querySelectorAll("[data-frame]").forEach(b=>b.onclick=()=>to(Number(b.dataset.frame)));
slider.oninput=()=>to(Number(slider.value));
speed.onchange=()=>films.forEach(v=>v.playbackRate=Number(speed.value));
play.onclick=start;
document.onkeydown=e=>{
  if(e.altKey||e.metaKey||e.ctrlKey||e.target.closest("select,input"))return;
  if(e.code==="Space"&&!e.target.closest("button,a")){e.preventDefault();start();}
  if(e.code==="ArrowLeft"||e.code==="ArrowRight"){e.preventDefault();to(wanted+(e.code==="ArrowRight"?1:-1));}
};
document.addEventListener("visibilitychange",()=>{if(document.hidden&&running)to(wanted);});
show(false,false);
