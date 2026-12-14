"""Where did the extra patch go? Fixed-photo support and planned visibility on untouched decodes."""
from sam_pair_trace import band,contour,crop,label,ImageDraw,Image,np,cv2,Path,BASE,OUT,sha,read,load,save,sys
import surface_trace as st
from scipy.ndimage import map_coordinates

D=BASE/'sam_pair1'
ROOTS=(BASE/'click',D)
PLANS=(BASE/'click/grid/s04_fork',D/'grid/roast_fork')
RUNS=('ltx_click','ltx_sam')
FR=[30,38,42,46,52,56,60,64]


def sample(img,uv):
    factor=img.shape[1]/640
    assert img.shape[0]==480*factor and img.dtype==np.uint8
    yx=(uv*factor-.5)[:,::-1].T
    assert (yx>=0).all() and (yx<np.array(img.shape[0:2])[:,None]-1).all()
    return np.stack([map_coordinates(h.astype(np.float32),yx,order=1) for h in img.transpose(2,0,1)],axis=1)


def signal(a,b,x):
    d=b.astype(float)-a
    c=x.astype(float)-a
    assert a.shape==b.shape==x.shape and len(b)>0 and np.sum(d*d)>0.
    return dict(n=len(x),delta=float(abs(c).mean()),photo_to_receiver=float((c*d).sum()/(d*d).sum()),
                brightness_change=float((c@[.299,.587,.114]).mean()))


def prepare(dest):
    dest.mkdir()
    r=read(BASE/'click_key.json')['s04']
    assert sha(BASE/r['src'])==r['src_sha']
    hist=load(BASE/r['src'])['target']
    orig,paired=[load(d/'inputs/s04/scene.npz') for d in ROOTS]
    photo=orig['photo']
    assert np.array_equal(photo,paired['photo'])
    labels=[]
    for root,g in zip(ROOTS,PLANS,strict=True):
        ident=read(root/'inputs/s04/identity.json')
        rec=read(g/'complete.json')
        assert rec['request']==ident and rec['control_sha256']==sha(g/'control.npz')
        m=load(g/'control.npz')['labels']
        assert np.array_equal(m[0]==1,load(root/'inputs/s04/scene.npz')['target'])
        labels.append(m)
    extra=paired['target']&~orig['target']
    recovered=extra&hist
    outside=extra&~hist
    shared=hist&orig['target']&paired['target']
    assert recovered.sum()==read(D/'delta.json')['recovered'] and outside.sum()==read(D/'delta.json')['added_outside']
    assert (recovered&(labels[0][64]==0)&(labels[1][64]==0)).sum()==recovered.sum()
    config=dict(video_arm=list(RUNS),old_reference=r['src_sha'],plans=[sha(g/'control.npz') for g in PLANS],
        poses=[sha(g/'motion.npz') for g in PLANS],time=[48,64],display=FR,
        masks=['added_inside_historical_outline','added_outside_historical_outline','previous_and_new_inside'],
        position='sample decoder RGB at input pixel centers; common background visible at each t in both plans',
        receiver='fixed new control t64, same A and B. Projection zero at photo, one at this fitted color. Not a true empty plate.',
        load='new plan exact 3D visible photo points inside recovered patch, also record the subset safe from boundaries at 3px',
        caveat='planned locations and visibility alone do not establish identity. Selection also changes inferred shape and insertion pose.',
        code=sha(Path(__file__)))
    save(dest/'plan.json',config)
    keys,data=st.scene(D/'inputs/s04')
    clip,uv,active,safe,h=st.tracks(PLANS[1],keys,data,photo,'fork',config['poses'][1])
    core=data[-3].astype(bool)
    idx=recovered[core]
    comp=shared[core]
    assert active.shape==(35,len(idx)) and not (idx&comp).any()
    assert np.array_equal(clip[0],photo) and (active&idx).any()
    print('restored',int(recovered.sum()),'core',idx.sum(),'visible 64',int((active[-1]&idx).sum()),'guarded',int((safe[-1]&idx).sum()))
    with (dest/'basis.npz').open('xb') as f:
        np.savez_compressed(f,recovered=recovered,outside=outside,shared=shared,photo=photo,old=orig['target'],new=paired['target'],labels=np.array(labels),
                            uv=uv,active=active,safe=safe,idx=idx,comp=comp,core=core,bg=clip[-1])
    save(dest/'binding.json',dict(cache=sha(dest/'basis.npz'),spec=sha(dest/'plan.json'),metadata=h))
    Image.fromarray(contour(contour(photo,recovered,(0,255,207)),outside,(253,191,37))).save(dest/'regions.png')

def readout(dest,out):
    out.mkdir()
    meta=read(dest/'binding.json')
    assert meta['cache']==sha(dest/'basis.npz') and meta['spec']==sha(dest/'plan.json')
    spec=read(dest/'plan.json')
    assert spec['code']==sha(Path(__file__))
    a=load(dest/'basis.npz')
    photo=a['photo']
    media=[]
    settings=[]
    receipts=[]
    for i,run in enumerate(RUNS):
        path=OUT/run/'planned/roast_fork/11'
        ctrl=OUT/(run+'_input')
        config=read(OUT/run/'settings.json')
        assert config['project_hooks']==[] and sha(ctrl/'protocol.json')==config['protocol_sha256']
        entry,=[v for v in read(ctrl/'protocol.json')['cases'] if v['key']=='roast_fork']
        rec=read(path/'complete.json')
        assert entry['from_dir']==PLANS[i].relative_to(BASE).as_posix()
        assert entry['condition_sha']==spec['plans'][i]==sha(PLANS[i]/'control.npz') and rec['raw_sha256']==sha(path/'raw.mp4')
        assert rec['layout_sha256']==[sha(ctrl/'roast_fork/planned.mp4')] and rec['first_sha256']==sha(ctrl/'roast_fork/first.png')
        assert rec in read(OUT/run/'finished.json')
        settings.append({k:v for k,v in config.items() if k not in ['input','uuid','protocol_sha256']})
        receipts.append(rec)
        media.append(st.decode(path/'raw.mp4'))
    assert settings[0]==settings[1]
    assert all(receipts[0][k]==receipts[1][k] for k in ['first_sha256','prompt','seed','frames','fps','tiling'])
    controls=[np.bitwise_xor.accumulate(load(g/'control.npz')['xor'],axis=0) for g in PLANS]
    assert np.array_equal(controls[0][0],controls[1][0])
    curve=[]
    for t in range(30,65):
        j=t-30
        row=dict(frame=t)
        clear=(a['labels'][:,t]==0).all(0)
        for key in ['recovered','outside','shared']:
            m=a[key]&clear
            rates=dict(positions=int(m.sum()),target=int(a[key].sum()))
            if m.any():
                uv=np.argwhere(m)[:,::-1]+.5
                rates['readings']=[signal(photo[m],a['bg'][m],sample(s[t],uv)) for s in controls+media]
            row[key]=rates
        for key in ['idx','comp']:
            choose=a[key]&a['active'][j]
            inside=a[key]&a['safe'][j]
            f=dict(core=int(a[key].sum()),visible=int(choose.sum()),guarded=int(inside.sum()))
            if inside.any():
                xy=a['uv'][j,inside]
                true=photo[a['core']][inside].astype(float)
                f['photo_l1']=[float(abs(sample(s[t],xy)-true).mean()) for s in (controls[1],media[1])]
            row[key]=f
        curve.append(row)
    late=curve[18:]
    assert len(late)==17 and late[0]['frame']==48
    final={}
    for key in ['recovered','outside','shared']:
        assert all(r[key]['positions']>0 for r in late)
        final[key]={z:np.mean([[item[z] for item in r[key]['readings']] for r in late],axis=0).tolist()
                    for z in ['photo_to_receiver','delta','brightness_change']}
        final[key].update(min_pixels=min(r[key]['positions'] for r in late),end_pixels=late[-1][key]['positions'])
    for key in ['idx','comp']:
        final[key]={z:float(np.mean([r[key][z] for r in late])) for z in ('core','guarded','visible')}
        final[key]['end']=late[-1][key]
    print(final)
    save(out/'report.json',dict(source=meta,order=['point_control','agreement_control','point_ltx','agreement_ltx'],
         late=final,curves=curve,movies=receipts))
    plate=band(a['old']|a['new'])
    page=Image.new('RGB',(1770,1098),'#f7f6ef')
    dr=ImageDraw.Draw(page)
    label(dr,30,22,'FOODSTATEEDIT     /     SAM3  →  LTX-2.5     /     seed 11',19,'#126959',True)
    label(dr,30,62,'烤土豆右边的焦皮，抬起后还留在盘里吗？',36,'#142f33',True)
    label(dr,30,120,'上面两行固定原位置，下面两行跟着计划位置。首列在照片上标出两种选区，其余列均为模型直接生成的画面。',21)
    for i,(tag,c) in enumerate([('只用点击',(255,184,63)),('点击与 food',(35,247,191))]):
        ref=crop(contour(photo,a['old' if i==0 else 'new'],c),plate,300)
        for b in range(2):
            y=172+b*446+i*203
            label(dr,26,y+78,['原位置','叉头'][b],19,'#126959',True)
            label(dr,26,y+112,tag,19)
            page.paste(ref.resize((252,189)),(161,y))
            for k,t in enumerate([30,38,44,54,64]):
                if i==0:
                    label(dr,438+264*k,y-29,'f'+str(t),17)
                box=plate if b==0 else band((a['labels'][:,t]==1).any(0))
                page.paste(crop(media[i][t],box,252),(438+264*k,y))
    label(dr,30,1044,'选区变化会影响三维重建、叉入姿态和原处补全。两条均用相同的首帧、描述和采样配置。',20)
    page.save(out/'contact.jpg',quality=97,subsampling=0)


if __name__=='__main__':
    assert __debug__ and len(sys.argv) in (2,3)
    cv2.setNumThreads(1)
    if len(sys.argv)==2:
        prepare(BASE/sys.argv[1])
    else:
        readout(BASE/sys.argv[1],BASE/sys.argv[2])
