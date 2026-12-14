"use strict";
const D=window.PICKUP;
const $=id=>document.getElementById(id);
const panels=["left","right"].map((name,index)=>{
  const box=$(name), v=box.querySelector("video");
  v.muted=true;
  return {box,v,index,cap:box.querySelector(".screen>span"),link:box.querySelector("a"),
          menu:box.querySelector("select"),zoom:$(index?"bZoom":"aZoom"),label:$(index?"bLabel":"aLabel")};
});
const left=panels[0],right=panels[1],hasLtx=Object.keys(D.models).includes("ltx");
const modes={vace:"VACE 成片"};
if(hasLtx)modes.ltx="LTX-2.5 成片";
modes.plan="动作控制";
modes.track=hasLtx?"控制与 VACE":"控制与成片";
if(hasLtx){modes.ltxTrack="控制与 LTX";modes.cross="同一方案换模型"}
let mode="vace",scene=0,seed=11,mark=true,focus="carry",item=D.scenes[0],version=0;
let selected=D.default.slice(),frame=0,playing=false,ready=false;
let picture,outline;
const crops=[174,196,176];
const last=64;
const pad=n=>String(n).padStart(2,"0");
function choices(el,data,active,change) {
  el.replaceChildren();
  for(const [key,val] of data) {
    const button=document.createElement("button");
    button.setAttribute("aria-pressed",String(key===active));
    if(typeof val==="string")button.textContent=val;
    else button.append(...val);
    button.onclick=()=>change(key);
    el.append(button);
  }
}
function pairMode(){
  return mode==="cross"?D.models.ltx.filter(k=>D.models.vace.includes(k)):
    mode==="plan"?Object.keys(item.controls):["ltx","ltxTrack"].includes(mode)?D.models.ltx:D.models.vace;
}
const trackMode=()=>mode==="track"||mode==="ltxTrack";
const trackingRecord=a=>item.videos[mode==="track"?"vace_"+a+"_"+seed:"ltx_"+a+"_11"];
function pairedExperiments(){
  const menu=$("pair"), available=pairMode();
  menu.hidden=trackMode()||mode==="cross";
  const presets=[
    ["看整体前后变化",...(mode==="vace"?D.default:[available[0],available.at(-1)])],
    ["看 12 与 24 帧的差别","native640","smooth24"],
    ["看滑入、接触与刺入","photo24","glide24"],
    ["看受力与夹点位置","glide24","legible24"],
    ["看抬升与转腕","legible24","lift24"],
    ["看反光与木纹","lift24","panel24"],
    ["看颜色约束","photo24","photo_cone24"],
    ["看表面跟踪的作用","photo_cone24","photo_surface24"],
    ["看采样修正 · 夹点","legible24","legible_surface24"],
    ["看采样修正 · 转腕","lift24","lift_surface24"],
    ["看采样修正 · 反光","panel24","panel_surface24"]
  ].filter(([_,a,b])=>available.includes(a)&&available.includes(b)&&a!==b);
  const initial=new Option("选择一组对比","");
  initial.disabled=true;
  menu.replaceChildren(initial,...presets.map(([name],j)=>new Option(name,String(j))));
  const pos=presets.findIndex(([_,a,b])=>a===selected[0]&&b===selected[1]);
  menu.value=pos<0?"":String(pos);
  menu.onchange=()=>{selected=presets[+menu.value].slice(1);loadPair(frame,playing)};
}
function menu(){
  const entries=D.scenes.map((v,i)=>{
    const img=new Image();img.src=v.folder+"photo.png";img.alt="";
    const div=document.createElement("span");
    div.innerHTML="<strong>"+v.food+"</strong><small>"+v.tool+"</small>";
    return [i,[img,div]];
  });
  choices($("cases"),entries,scene,i=>{scene=i;loadPair(0,true)});
  choices($("modes"),Object.entries(modes),mode,next=>{
    let prev=right.rec.arm;
    mode=next;
    const keys=pairMode();
    if(mode==="cross"){
      const a=keys.includes(prev)?prev:keys.at(-1);selected=[a,a];
    }else if(trackMode()){
      let a=keys.includes(prev)?prev:mode==="track"?D.default[1]:keys.at(-1);
      selected=[trackingRecord(a).control,a];
    }else if(mode==="vace")selected=D.default.slice();
    else if(mode==="plan")selected=["smooth24",keys.at(-1)];
    else selected=[keys[0],keys.at(-1)];
    loadPair(frame,playing);
  });
  pairedExperiments();
  $("seeds").parentNode.hidden=!["vace","track"].includes(mode);
  choices($("seeds"),[[11,"11"],[23,"23"]],seed,s=>{seed=s;loadPair(frame,playing)});
  choices($("focus"),[["carry","跟随食物"],["align","对齐原姿态"],["origin","固定原位"]],focus,f=>{focus=f;menu();paint()});
  $("source").href=item.folder+"photo.png";
  $("watch").textContent=item.focus+(focus==="align"?" 放大窗按规划点近似还原角度和尺度。周围背景随之转动，原片不变。":"");
  $("ref").textContent=item.key+"   /   "+item.source_sha256.slice(0,12);
  $("scope").textContent={
    vace:"同一张照片、提示词与种子。不同帧率共享真实时间轴，初始噪声的维度不同。",
    ltx:"同一张照片、布局管线与种子 11。所有片段均来自 LTX-2.5 原始输出。",
    plan:"下列两段都是进入视频模型前的几何控制预览。显示用 MP4 经过压缩。",
    track:"左边是输入控制预览，右边是对应的 VACE 成片。保留区域和采样修正不会直接显示在控制画面上。",
    ltxTrack:"左边是 640 × 480 的控制预览。生成前将它放大到 768 × 576，右边是 LTX-2.5 的原始解码成片。",
    cross:"使用同一运动方案与种子 11。VACE 和 LTX-2.5 的分辨率、模型、采样方式各不相同。"
  }[mode];
  $("stats").hidden=trackMode()||["plan","cross"].includes(mode);
}
function record(index){
  const arm=selected[index];
  if(mode==="plan"||trackMode()&&index===0){
    const c=item.controls[arm];return {file:c.file,control:arm,arm,model:"plan"};
  }
  const model=mode==="cross"?(index?"ltx":"vace"):["ltx","ltxTrack"].includes(mode)?"ltx":"vace";
  return item.videos[model+"_"+arm+"_"+(mode==="vace"||mode==="track"?seed:11)];
}
function preparePanel(panel) {
  const {index,menu}=panel, rec=record(index);
  panel.rec=rec;
  const options=trackMode()&&index===0?[rec.arm]:pairMode();
  if(!options.includes(rec.arm))throw new Error("未找到对应条件 "+rec.arm);
  menu.replaceChildren(...options.map(k=>new Option(D.titles[k],k)));
  menu.value=rec.arm;
  menu.disabled=(trackMode()||mode==="cross")&&index===0;
  menu.onchange=()=>{
    selected[index]=menu.value;
    if(trackMode())selected[0]=trackingRecord(selected[1]).control;
    if(mode==="cross")selected[0]=selected[1];
    loadPair(frame,playing);
  };
  const plan=item.controls[rec.control];
  panel.fps=plan.fps;panel.pts=plan.points;panel.align=plan.align;
  const label={plan:"控制预览",vace:"VACE",ltx:"LTX-2.5"}[rec.model];
  panel.cap.textContent=label+" · "+plan.fps+" fps";
  panel.link.href=item.folder+rec.file;
  panel.link.title=rec.file;
  panel.title=(index?"B":"A")+"　"+label+" / "+D.titles[rec.arm];
  panel.label.textContent=panel.title;
}
function metrics(){
  if($("stats").hidden)return;
  const readings=[
    ["原位残留投影","source_projection",3],
    ["照片纹理相关","photo_texture_r",3],
    ["餐具偏色","tool_ab",2],
    ["表面时序残差","surface_temporal_excess",2],
    ["背景 PSNR · dB","protected_psnr",1]];
  const items=readings.map(([label,key,dp])=>{
    const a=document.createElement("div");
    let vals=panels.map(p=>p.rec.stats[key]);
    if(key==="source_projection")vals=vals.map(Math.abs);
    a.innerHTML="<span>"+label+"</span><b>"+vals[0].toFixed(dp)+"</b><i>→</i><b>"+vals[1].toFixed(dp)+"</b>";
    return a;
  });
  document.querySelector(".readings").replaceChildren(...items);
}
function message(error){
  $("notice").textContent="无法读取本地媒体。请先完整解压文件夹，保留 media 目录。"+error;
  console.error(error);
}
function videoLoad(panel){
  return new Promise((resolve,reject)=>{
    const v=panel.v;
    v.onloadeddata=()=>resolve();
    v.onerror=()=>reject(new Error(panel.rec.file+" / "+v.error.message));
    v.src=panel.link.href;
    v.load();
  });
}
async function loadPair(target=0,resume=true){
  const gen=++version;
  stop();ready=false;$("notice").textContent="";
  item=D.scenes[scene];
  menu();panels.forEach(preparePanel);metrics();
  picture=new Image();outline=new Image();
  picture.src=item.folder+"photo.png";outline.src=item.folder+"target.png";
  await Promise.all([...panels.map(videoLoad),picture.decode(),outline.decode()]);
  if(gen!==version)return;
  for(const p of panels){
    if(Math.abs(p.v.duration-p.pts.length/p.fps)>.025)
      throw new Error("视频时长与时间轴不符 "+p.rec.file+" "+p.v.duration);
  }
  ready=true;jump(target);
  if(resume)run();
}
function crop(canvas,video,point,warp=null) {
  const ctx=canvas.getContext("2d");
  const w=crops[scene], h=w*canvas.height/canvas.width;
  const x=Math.max(0,Math.min(640-w,point[0]-w/2));
  const y=Math.max(0,Math.min(480-h,point[1]-h/2));
  const draw=(src,scale)=>ctx.drawImage(src,x*scale,y*scale,w*scale,h*scale,0,0,canvas.width,canvas.height);
  if(video){
    if(video.readyState<2)return;
    if(warp===null)draw(video,video.videoWidth/640);
    else{
      ctx.save();
      ctx.fillStyle="#191d22";ctx.fillRect(0,0,canvas.width,canvas.height);
      ctx.scale(canvas.width/w,canvas.height/h);
      ctx.translate(-x,-y);
      const t=new DOMMatrix(warp).inverse();
      ctx.transform(t.a,t.b,t.c,t.d,t.e,t.f);
      ctx.drawImage(video,0,0,640,480);
      ctx.restore();
    }
  }else{
    draw(picture,1);
    if(mark)draw(outline,1);
  }
}
function paint(){
  if(!ready)return;
  $("clock").value=frame;
  $("elapsed").textContent=(frame/24).toFixed(2);
  $("index").textContent="f"+pad(frame)+" / 64";
  crop($("photo"),null,item.object);
  for(const p of panels) {
    const j=Math.floor(frame*p.fps/24);
    crop(p.zoom,p.v,focus==="carry"?p.pts[j]:item.object,focus==="align"?p.align[j]:null);
    const hidden=item.controls[p.rec.control].visible_pixels[j]===0;
    p.label.textContent=p.title+(hidden?" · 控制中完全遮挡":"");
  }
}
function stop(){
  playing=false;panels.forEach(p=>p.v.pause());$("toggle").textContent="▶";
}
function jump(t){
  if(!ready)return;
  stop();
  frame=Math.max(0,Math.min(last,Math.round(t)));
  for(const p of panels)p.v.currentTime=(Math.floor(frame*p.fps/24)+.10)/p.fps;
  paint();
}
function run(){
  if(!ready||playing)return;
  if(frame>=last)jump(0);
  const gen=version;
  playing=true;$("toggle").textContent="Ⅱ";
  for(const p of panels) {
    p.v.playbackRate=Number($("speed").value);
    p.v.play().catch(e=>{if(gen===version&&playing){stop();message(e.message)}});
  }
}
function tick(){
  if(ready&&playing){
    const t=right.v.currentTime;
    if(right.v.ended||t>=65/24-.002){
      jump(0);run();
    }else{
      if(Math.abs(left.v.currentTime-t)>.052&&!left.v.seeking)left.v.currentTime=t;
      const i=Math.min(last,Math.floor(t*24));
      if(i!==frame){frame=i;paint()}
    }
  }
  requestAnimationFrame(tick);
}
$("toggle").onclick=()=>playing?stop():run();
$("prev").onclick=()=>jump(frame-1);
$("next").onclick=()=>jump(frame+1);
$("clock").oninput=e=>jump(Number(e.target.value));
$("speed").onchange=()=>panels.forEach(p=>p.v.playbackRate=Number($("speed").value));
$("mark").onclick=()=>{
  mark=!mark;$("mark").textContent=mark?"隐藏轮廓":"显示轮廓";paint();
};
for(const [i,label] of [[0,"原图"],[16,"接近"],[26,"接触"],[41,"离盘"],[64,"抬起"]]){
  const b=document.createElement("button");
  b.style.left=i/last*100+"%";b.textContent=label;b.onclick=()=>jump(i);$("events").append(b);
}
for(const p of panels){p.v.addEventListener("seeked",paint);p.v.onclick=()=>$("toggle").click()}
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==="SELECT")return;
  if(e.code==="Space"&&e.target.tagName!=="BUTTON"){$("toggle").click();e.preventDefault()}
  if(e.code==="ArrowLeft"||e.code==="ArrowRight"){jump(frame+(e.code==="ArrowLeft"?-1:1));e.preventDefault()}
});
window.addEventListener("unhandledrejection",e=>message(e.reason.message));
$("total").textContent=D.scenes.reduce((n,c)=>n+Object.keys(c.videos).length,0)+" 段模型原片";
$("protocol").textContent="VACE 使用 Wan2.1-VACE-1.3B，640 × 480，种子 11 和 23。"+
  (hasLtx?"LTX-2.5 使用 22B 蒸馏版与 Layout-to-Render 控制适配器，768 × 576，种子 11。":"")+
  "时间轴采用 24 fps。12 fps 的 33 帧在预览中对应 0、2、4…64，逐帧定位时保持上一帧。控制输入与模型原片分开存放，绿色轮廓仅标注原图中重建的目标。";
requestAnimationFrame(tick);
loadPair();
