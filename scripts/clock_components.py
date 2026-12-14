"""Separate moving the release point from changing progress along the 3-D path."""
from closure_lift import current,progress,Path,plans,np,sys,prepare,read,load,save,sha,T,OBS,calibrated_scene,curve,time_map,cv2
from retime_lift import metrics
from ray_sheets import label,Image,ImageDraw

ARMS=['old','linear','optimized']


def run_clock(row,out,d):
    src,base=Path(row['src']),Path(row['base'])
    key=row['key']
    ref,rec=current(row)
    folder=T/'beat2'/key
    _,x,s,target=prepare(src,read(ref/'complete.json')['tool'],out/key)
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    path=curve(cam,load(base/'motion.npz'),read(base/'withdraw.json'))
    theta=np.array(rec['theta'])
    prior,modified=[load(p/'motion.npz') for p in (ref,folder)]
    info=read(folder/'orientation.json')
    assert info['old_sha256']==sha(ref/'motion.npz') and info['new_sha256']==sha(folder/'motion.npz')
    m='material_poses_camera'
    v=np.linspace(0.,1.,129)
    b=np.arange(37)
    rows={}
    for k,u,g in [('old',np.maximum(0,(v*32-2)/30),np.clip((b-2)/30,0,1)),
                  ('linear',v,np.minimum(1,b/32.)),
                  ('optimized',time_map(v,d),time_map(np.minimum(1.,b/32.),d))]:
        P,_,C=path(u,theta)
        pose,M,_=path(g,theta)
        if k in ('old','optimized'):
            refpose=(prior if k=='old' else modified)
            assert np.max(abs(refpose[m][28:]-M))<1.e-8 and np.max(abs(refpose['poses_camera'][28:]-pose))<1.e-8
        trace=progress(s['model'],x['target'],cam['K'],M[:35])
        rows[k]=dict(**trace,budget=metrics(P,C,cam['W']).tolist())
    return rows


def aggregate(rows):
    r={}
    for k in ARMS:
        group=[val[k] for val in rows.values()]
        z={m:np.median(np.array([q[m] for q in group]),0).tolist() for m in ('fraction','half','full_half','onset','motion_R')}
        ratio=np.array([np.array(q[k]['budget'])/np.array(q['old']['budget']) for q in rows.values()])
        z.update(median_ratio=np.median(ratio,(0,2)).tolist(),max_ratio=ratio.max((0,2)).tolist())
        r[k]=z
    return r


def real_summary():
    a=read(OBS)
    inp=T/'rhythm/timing_a/measurements.json'
    assert a['sources']['hashes']['measurements.json']==sha(inp)
    x=[q for q in read(inp) if q['mode']=='real' and 'fraction' in q['attach_windows'][-1]]
    table={q['key']:q['attach_windows'][-1] for q in x}
    ref=a['real']['attach']
    assert list(table)==ref['complete_keys'] and len(x)==5
    return dict(clips={k:dict(t=v['observed_s'],fraction=v['fraction'],R=v['displacement_R']) for k,v in table.items()},
                R=ref['median_R'],fraction=ref['median_fraction'],t=ref['median_time_s'])


def plot(out,agg,real):
    im=Image.new('RGB',(1616,858),'#f8f7f1')
    draw=ImageDraw.Draw(im)
    label(draw,60,40,'夹稳之后，食物多久开始动？',38,bold=True)
    label(draw,60,105,'同一条三维抬起路径    /    8 个控制计划    ·    5 段实拍参考    /    共同从 f28 计算控制位移',22,col='#4d645e')
    colors=['#8a7061','#5171a7','#006455','#bf4a20']
    for i,n in enumerate(['原方案，f30 启动','只提前到 f28','提前并重排速度','实拍中位数']):
        x=72+i*372
        draw.line((x,184,x+35,184),width=6,fill=colors[i])
        label(draw,x+49,171,n,22,colors[i],True)
    for c,(title,limit,step) in enumerate([('位移 / 目标等面积半径',1.6,.4),('位移 / 约 0.6 秒时的位移',1.,.25)]):
        left=123+766*c
        label(draw,left-35,238,title,25,bold=True)
        for i in range(5):
            v=i*step
            y=662-340*v/limit
            txt=f'{100*v:.0f}%' if c else f'{v:.1f}'
            draw.line((left,y,left+610,y),fill='#d5ddd7',width=2)
            label(draw,left-76,y-9,txt,19,'#516663')
        for i in range(4):
            x=left+200*i
            label(draw,x-9,683,f'{i*.2:.1f}',18,'#516663')
        label(draw,left+629,683,'秒',17,'#516663')
        for i,k in enumerate(ARMS+['real']):
            if k=='real':
                t=real['t']
                y=real['fraction' if c else 'R']
            else:
                t=np.array([2,5,10,14])/24.
                y=agg[k]['fraction'] if c else np.array(agg[k]['motion_R'])[[2,5,10,14]]
            pt=[(int(left+1000*a),int(round(662-340*b/limit))) for a,b in zip([0,*t],[0,*y],strict=True)]
            draw.line(pt,fill=colors[i],width=5)
            for x,y in pt[1:]:
                draw.ellipse((x-7,y-7,x+7,y+7),fill=colors[i],outline='white',width=2)
    label(draw,60,754,'横轴从闭合位置计时。实拍按各自的固定时刻对齐，取最近的原生帧。点之间的连线只为方便阅读。',21)
    label(draw,60,794,'两图均为屏幕运动。右图先对每条轨迹归一化，再取中位数。实拍参与了速度拟合，这里没有使用生成视频的测量。',20,'#52635e')
    im.save(out/'timing.png')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    root=T/sys.argv[1]
    root.mkdir()
    d=np.asarray(read(T/'beat2/clock.json')['d'])
    q={v['key']:run_clock(v,root,d) for v in plans()}
    assert len(q)==8
    ref=real_summary()
    agg=aggregate(q)
    for k,r in agg.items():
        print(k,np.round(r['fraction'],4),np.round(r['half'],4),np.round(r['median_ratio'],3),np.round(r['max_ratio'],3))
    save(root/'stages.json',dict(code=sha(Path(__file__)),units='f28 common, 32 frame horizon',raw=q,real=ref,summary=agg))
    plot(root,agg,ref)
