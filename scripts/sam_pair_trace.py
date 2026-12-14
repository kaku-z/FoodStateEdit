"""Overlay the two SAM3 decisions, check initial assignment and locate the omitted edge."""
from carry_media import BASE,OUT,sha,NAMES,TYPE,np,cv2,sys,read,save,Image,ImageDraw,label,viewport,crop,Path
from prepare_projected_pickup import load


def band(i):
    pos=np.where(i)
    x0,x1=pos[1].min(),pos[1].max()+1
    y0,y1=pos[0].min(),pos[0].max()+1
    l=20*int(np.ceil(max(148,1.35*(x1-x0),1.8*(y1-y0))/20))
    x,y=np.clip(np.round([.5*(x0+x1)-.5*l,.5*(y0+y1)-.375*l]),0,[640-l,480-l]).astype(int)
    return np.array([x,y,x+l,y+3*l//4])


def contour(img,region,color,point=None):
    border=cv2.findContours(region.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    rgb=img.copy()
    cv2.drawContours(rgb,border,-1,(8,27,32),3,cv2.LINE_AA)
    cv2.drawContours(rgb,border,-1,color,1,cv2.LINE_AA)
    if point is not None:
        cv2.circle(rgb,point,4,(1,20,32),-1,cv2.LINE_AA)
        cv2.circle(rgb,point,3,(255,255,255),-1,cv2.LINE_AA)
    return rgb


def compare(d):
    ref=read(BASE/'click_key.json')
    stats=[]
    for row in read(d/'choices.json'):
        name=row['file']
        old=load(BASE/'click/inputs'/name/'scene.npz')
        a=old['target']
        b=np.array(Image.open(d/name/'target.png'))>0
        assert sha(d/name/'target.png')==row['target_sha']
        assert sha(BASE/ref[name]['src'])==ref[name]['src_sha']
        r=load(BASE/ref[name]['src'])['target']
        assert a.shape==b.shape==r.shape and r.sum()>0
        def counts(m):
            return dict(px=int(m.sum()),miss=int((r&~m).sum()),extra=int((m&~r).sum()),iou=float((m&r).sum()/(m|r).sum()))
        stats.append(dict(name=name,old=counts(a),chosen=counts(b),change=int((a^b).sum())))
        print(name,stats[-1],flush=True)
    save(d/'agreement.json',stats)
    changed,=[s['name'] for s in stats if s['change']]
    assert changed=='s04'
    a,b=[load(p/'inputs'/changed/'scene.npz') for p in [BASE/'click',d]]
    r=load(BASE/ref[changed]['src'])['target']
    assert np.array_equal(a['photo'],b['photo'])
    q=read(d/changed/'choice.json')
    point=q['src']['xy']
    food=np.array(Image.open(d/changed/'food.png'))>0
    u,v=a['target'],b['target']
    group=[BASE/'click/grid/s04_fork',d/'grid/roast_fork']
    labels=[]
    rgb=[]
    table=[]
    for g,mask in zip(group,[u,v],strict=True):
        records=read(g/'complete.json')
        assert records['tool']=='fork' and records['control_sha256']==sha(g/'control.npz')
        ar=load(g/'control.npz')
        seq=np.bitwise_xor.accumulate(ar['xor'],axis=0)
        assert np.array_equal(seq[0],a['photo'])
        rgb.append(seq)
        m=ar['labels']
        labels.append(m)
        assert np.array_equal(m[0]==1,mask)
        assert not np.any(mask&(m[-1]==1))
        table.append(dict(mask_px=int(mask.sum()),post_coverage=int(((m[-1]==1)&mask).sum()),
                         net_center_shift_px=float(np.linalg.norm(np.mean(np.argwhere(m[-1]==1),0)-np.mean(np.argwhere(mask),0)))))
    extra=v&~u
    assert np.any(extra) and (r&extra).any()
    window=band(u|v|r)
    # Residue is measured against the same photo on the same missed pixels in both arms.
    common=r&extra&(labels[0][-1]==0)&(labels[1][-1]==0)
    assert common.sum()>200
    for i in range(2):
        delta=np.abs(rgb[i][64].astype(float)-rgb[i][0]).mean(2)[common]
        table[i].update(core=int(common.sum()),f64_delta_vs_photo=float(delta.mean()),
                        f64_within_5_fraction=float((delta<=5).mean()))
    save(d/'delta.json',dict(table=table,added=int(extra.sum()),old_only=int((u&~v).sum()),
                             recovered=int((extra&r).sum()),added_outside=int((extra&~r).sum())))
    page=Image.new('RGB',(1516,1140),'#f6f6ef')
    dr=ImageDraw.Draw(page)
    label(dr,32,25,'FOODSTATEEDIT     /     SAM3     ·     两种提示，同一个落点',21,'#1b6f5f',True)
    label(dr,32,69,'只点一次，能把右边的焦皮一起带走吗？',40,'#13353b',True)
    label(dr,32,126,'每行第三列固定在原位置，第四列跟随食物。先看三维控制，保留模型生成前的差别。',21,'#475952')
    def line(y,tiles,titles):
        for k,(tile,title) in enumerate(zip(tiles,titles,strict=True)):
            label(dr,32+366*k,y,title,21,'#184e4e',True)
            page.paste(tile,(32+366*k,y+36))
    frames=[a['photo'],contour(a['photo'],u,(255,184,63),point),
            contour(a['photo'],food,(230,241,255),point),contour(a['photo'],v,(35,247,191),point)]
    line(180,[crop(im,window,352) for im in frames],
         ['输入照片','只看点击分数','同一模型的 food 实例','结合两种提示'])
    for i,title in enumerate(['只看点击分数','点击与 food 一致性']):
        end=band(labels[i][-1]==1)
        line(493+i*313,[crop(rgb[i][f],win,352) for f,win in [(0,window),(38,window),(64,window),(64,end)]],
             [title+' · 原图','f38 · 接触后','f64 · 原来的位置','f64 · 叉上那一块'])
    label(dr,32,1116,'同一张开发照片与相机观测。重新建模后，叉入位置、抬升路径和底层补全都可能随选区改变。',16,'#516163')
    page.save(d/'control.jpg',quality=98,subsampling=0)
    print(table)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    compare(BASE/sys.argv[1])
