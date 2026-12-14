"""Raw pairs for a changed withdrawal clock, endpoint placement and two additional photographs."""
from intervention_cases import DEST,BASE,OUT,NAMES,TYPE,read,save,clip,evidence,copy,sys,np,cv2


def timing(key):
    a=read(BASE/'beat2'/key/'orientation.json')
    b=read(BASE/'beat3'/key/'orientation.json')
    assert a['old_sha256']==b['old_sha256'] and b['binding']['bind_frame']==28
    assert a['binding']['bind_frame']==28 and a['relative_volume_error']<1.e-8
    result=[]
    for label,z,name in [('原节奏',a,'fixed28_prior'),('提前',a,'fixed28_new'),('连续积分',b,'fixed28_new')]:
        result.append(f"{label} · f28 后第 5 帧达到短窗位移的 {z[name]['fraction'][1]:.1%}")
    return ['原节奏','提前起步','提前并放缓收尾'],result


def view(key):
    a=read(BASE/'view2'/key/'orientation.json')
    assert a['before']['score']>a['after']['score']
    return ['原落点','调整落点'],[f"相似背景干扰 {a[k]['score']:.3f} · {label}" for k,label in
        [('before','不移动'),('after',f"移动约 {np.linalg.norm(a['shift_px']):.0f} 像素")]]


def extend(key):
    if key=='s07_fork':
        return ['原背面','调整背面'],['原背面体积估计','按支撑余量限制背面收缩幅度']
    assert key=='s08_fork'
    return ['修正进场','调整转角'],['修正后叉子能从右侧进场','沿同一路径少露出推测背面']


def compare(group):
    root=DEST/group
    root.mkdir()
    tag,describe,count={'timing':('ltx_beat',timing,8),'view':('ltx_view',view,3),'extend':('ltx_extra_fix',extend,2)}[group]
    entries=read(OUT/(tag+'_input')/'protocol.json')['cases']
    assert len(entries)==count
    rows=[]
    for r in entries:
        k=r['key']
        dish,tool=k.split('_')
        if group=='extend':
            old={'s07_fork':'ltx_ext_turn','s08_fork':'ltx_recovered'}[k]
            name={'s07':'炖牛肉','s08':'炸鸡'}[dish]
        else:
            old={'fork':'ltx_ray','chopsticks':'ltx_coupled'}[tool]
            name=NAMES[dish]
        arms=[old,tag,'ltx_bound'] if group=='timing' else [old,tag]
        v,m=zip(*[clip(t,k,root) for t in arms],strict=True)
        assert m[0].shape==m[1].shape==(65,480,640) and (m[0]!=m[1]).any()
        labels,info=describe(k)
        title=name+' · '+TYPE[tool]
        row=evidence(root,k,OUT/(tag+'_input')/k/'first.png',m,v,labels,title)
        row.update(info=info)
        if group in ('timing','view'):
            copy(BASE/r['from_dir']/'control.jpg',root/k/'controls.jpg')
        if group=='timing':
            assert v[2]['path']=='beat3/'+k
            copy(BASE/v[2]['path']/'control.jpg',root/k/'bounded.jpg')
        rows.append(row)
        print(k,info,flush=True)
    save(root/'data.json',rows)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    compare(sys.argv[1])
