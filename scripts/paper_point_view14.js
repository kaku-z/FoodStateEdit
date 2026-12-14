'use strict';
const markerData=new Map(),selection=new Map();
function material(){
 const source=SURFACE[key];
 if(!markerData.has(key)){
  const decode64=e=>Uint8Array.from(atob(e),ch=>ch.charCodeAt(0));
  const v=new Float64Array(decode64(source.points).buffer), bits=decode64(source.visible);
  if(v.length!==8*source.n||bits.length!==Math.ceil(source.n*140/8))throw Error('Surface size '+key);
  markerData.set(key,{v,bits});
 }
 if(!selection.has(key))selection.set(key,source.default);
 const {v,bits}=markerData.get(key),i=selection.get(key),index=i*8,n=source.n;
 const at=(a,t)=>{
  if((a!==1&&a!==2)||t<30||t>64)throw Error('Outside calibrated range');
  const j=index+2+3*(a-1), h=source.camera[t-30];
  const w=k=>h[k]*v[j]+h[k+1]*v[j+1]+h[k+2]*v[j+2]+h[k+3];
  const bit=k=>(bits[k>>>3]>>>(k&7))&1, k=((a-1)*35+t-30)*n+i;
  const z=w(8);
  if(!(z>0))throw Error('Invalid depth');
  return [w(0)/z,w(4)/z,bit(k)+bit(70*n+k)];
 };
 return {at,x:v[index],y:v[index+1],i,v};
}
function placePoint(ev){
 if(!loaded||!$('show').checked)return;
 stop();
 const rect=$('input0').getBoundingClientRect();
 const [l,u,r,b]=$('crop').checked?S().crops[0]:[0,0,640,480];
 const x=l+(r-l)*(ev.clientX-rect.left)/rect.width, y=u+(b-u)*(ev.clientY-rect.top)/rect.height;
 const {v}=material();
 let s=Infinity,chosen=-1;
 for(let i=0;i<v.length;i+=8){
  let d=(x-v[i])**2+(y-v[i+1])**2;
  if(d<s){s=d;chosen=i/8}
 }
 if(s>36){
  T('pickhelp',Z('请点在指定食物上。6 像素内没有可回投的原图点，选点未改变。','Click on the requested food. No mapped point lies within 6 px. The selection is unchanged.'));
  return;
 }
 selection.set(key,chosen);$('probe').checked=true;
 if(f<30)set(30);else draw();
}
function markSpot(ctx,scale,slot,original){
 if(!$('probe').checked||(!original&&(slot===0||f<30)))return;
 const q=material(),[x,y,vis]=original?[q.x,q.y,2]:q.at(slot,f);
 if(!vis)return;
 ctx.save();ctx.translate(x,y);ctx.scale(1/scale,1/scale);
 if(vis===1)ctx.setLineDash([5.5,4]);
 ctx.beginPath();ctx.arc(0,0,13,0,Math.PI*2);
 for(let k=0;k<4;k++){ctx.rotate(Math.PI/2);ctx.moveTo(16,0);ctx.lineTo(22,0)}
 for(const [w,c] of [[5.5,'#16303a'],[2.9,'#f9ff77']]){ctx.lineWidth=w;ctx.strokeStyle=c;ctx.stroke()}
 ctx.restore()
}
function spotLabels(){
 T('probelab',Z('同一点投影','Project a point'));
 T('resetpoint',Z('默认点','Reset point'));
 T('askpoint',Z('点原图里的食物，查看同一点在两套规划中的位置。','Click the food in the photograph to project one point through both plans.'));
 T('innerTitle',Z('同一处纹理跟着哪条路径？','Which projection carries the local texture?'));
 T('innerHelp',Z('在两套控制都可见的食物内部，用两种投影读同一批原图点对的明暗顺序。表中每一行固定一段成片，只换读取坐标。分母保留全部原图权重，读数越高，方向相符的证据越多。','Use the same input point pairs inside the food visible to both plans. Each row holds one output fixed and changes only the sampling positions. Higher scores indicate more evidence for the original contrast order. The full input weight remains in the denominator.'));
 const m=C().material;
 const box=$('innerRows');box.replaceChildren();
 const rows=[
  [Z('读取位置 →','Read at →'),Z('平面投影','Plane'),Z('立体投影','Solid'),Z('自身减互换','Own − swapped')],
  [Z('平面成片','Plane output'),m.J_PP.toFixed(3),m.J_PS.toFixed(3),plus(m.J_PP-m.J_PS,3)],
  [Z('立体成片','Solid output'),m.J_SP.toFixed(3),m.J_SS.toFixed(3),plus(m.J_SS-m.J_SP,3)]];
 rows.forEach((values,i)=>{
   let r=document.createElement('tr');values.forEach((v,j)=>{
    let cell=document.createElement(i&&j?'td':'th');cell.textContent=v;
    if(i===j&&i>0)cell.className='diag';r.append(cell)
   });box.append(r)
 });
 const pct=(100*m.C).toFixed(1)+'%';
 T('innerSummary',Z('第 30–64 帧，共同可见权重 '+pct+'。自身坐标平均优势 W = '+plus(m.W,3)+'，两边都用自身坐标时，立体减平面 = '+plus(m.own_gap,3)+'。W 反映响应，不能直接证明哪边更真实。','Frames 30–64, shared weight '+pct+'. Mean own-location advantage W = '+plus(m.W,3)+'. Using each plan’s own positions, solid minus plane = '+plus(m.own_gap,3)+'. W measures responsiveness, not realism.'));
}
function spotStatus(){
 const on=$('probe').checked;
 $('resetpoint').hidden=!on;$('pointLine').hidden=!on;
 $('input0').style.cursor='crosshair';
 const q=material();
 T('pickhelp',on?Z('黄色标记是规划投影，成片未参与定位。虚线靠近遮挡边界，无证据时隐藏。','Yellow marks projected locations from the plans. Dashes flag edge risk. Unsupported points are hidden.'):Z('也可以打开「同一点投影」看默认位置。','Or enable Project a point to see the default location.'));
 if(!on)return;
 const txt=Z('原图点 ','Input ')+'('+q.x+', '+q.y+')';
 if(f<30){
  T('pointLine',txt+Z('　逐点投影从第 30 帧开始。','　Projections begin at frame 30.'));
  return;
 }
 const a=q.at(1,f),b=q.at(2,f),names=Z(['未确认可见','边缘','可见'],['unconfirmed','edge','visible']);
 const statement=Z('　平面 ','　Plane ')+names[a[2]]+Z('　立体 ','　Solid ')+names[b[2]];
 T('pointLine',txt+statement+Z('　投影距离 ','　Separation ')+Math.hypot(a[0]-b[0],a[1]-b[1]).toFixed(2)+' px');
}
