"""Publish a fixed set of local comparisons. Never resample a generated movie."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys
from measure_pickup_sequence import OUT,KEYS,control,read,sha,np,cv2,GEOMETRY
from prepare_native_pickup import HIST,first

BASE=Path(__file__).parent/'pickup_gallery'
SCENES=(
    ('土豆','叉取','留意斜尖、焦边与四根叉齿的前后遮挡。叉子抬起时，原位置应该露出白盘。'),
    ('西兰花','筷夹','留意左侧浅色梗与深绿花冠。夹住以后，两根筷子应该带着同一块移动，盘中的另一块留在原处。'),
    ('菠萝','勺取','留意果块的长短边。勺沿应该滑到果块下方，抬起后相邻菠萝留在盘里。'))
TITLES={'old640':'旧版规划','reveal640':'额外锁定露出区','native640':'重建实体 · 12 fps',
        'smooth24':'重建实体 · 24 fps','optical24':'调整反射与光照','framed24':'腕部与画幅约束',
        'photo24':'照片表面与阴影','seated24':'接触与支撑','glide24':'连续接触与抬起',
        'yield24':'受压形变与避让','radiant24':'受压形变与实体反射',
        'optical640':'光照 · 12 fps','optical_cone640':'光照与限色 · 12 fps',
        'photo_cone24':'照片表面 · 限色','photo_surface24':'照片表面 · 表面去噪',
        'glide_cone24':'连续接触 · 限色','glide_surface24':'连续接触 · 表面去噪',
        'yield_cone24':'受压避让 · 限色','yield_surface24':'受压避让 · 表面去噪',
        'clear24':'受力平衡与邻物避让','clear_cone24':'平衡避让 · 限色','clear_surface24':'平衡避让 · 表面去噪',
        'legible24':'平衡避让与可见接触','legible_cone24':'接触可见 · 限色','legible_surface24':'接触可见 · 表面去噪',
        'arc24':'抬升、回撤与转腕','arc_cone24':'分段抬起 · 限色','arc_surface24':'分段抬起 · 表面去噪',
        'lift24':'分段抬升与转腕','lift_cone24':'分段抬升 · 限色','lift_surface24':'分段抬升 · 表面去噪',
        'roll24':'筷夹与转腕','roll_surface24':'筷夹转腕 · 表面去噪',
        'panel24':'反光与木纹','panel_surface24':'反光木纹 · 表面去噪',
        'balance24':'受力平衡与反射','balance_cone24':'受力平衡 · 限色','balance_surface24':'受力平衡 · 表面去噪',
        'radiant_cone24':'实体反射 · 限色','radiant_surface24':'实体反射 · 表面去噪'}


def exact(p,q):
    assert p.is_file() and not q.exists()
    shutil.copyfile(p,q)
    assert sha(p)==sha(q)


def display_motion(uv,n):
    # Display only. Fit all tracked photo points, never restrict decoded pixels to a mask.
    xy=(uv.astype(np.float64)+.5)*5/3
    H=np.column_stack((xy[0],np.ones(len(xy[0]))))
    assert H.shape[0]>100 and np.linalg.matrix_rank(H)==3
    C=np.linalg.pinv(H)@xy
    assert C.shape==(33,3,2) and np.allclose(C[0],np.eye(3,2))
    t=np.linspace(0,32,n)
    warp=np.column_stack([np.interp(t,np.arange(33),a) for a in C.reshape(33,6).T])
    assert np.isfinite(warp).all() and (np.linalg.det(warp[:,:4].reshape(n,2,2))>0).all()
    return warp.round(6).tolist()


def check_ltx_link(raw,receipt,plan):
    root=raw.parents[2]
    settings=read(root/'settings.json')
    inputs=OUT/settings['input']
    assert sha(inputs/'protocol.json')==settings['protocol_sha256']
    assert settings['sdk_sha256']=='62694073edae53c7ecb385a07f7d1090271551fcefaa182477bef99a7f1c949e'
    assert settings['project_hooks']==[] and settings['guide_frames']==[-1,0]
    assert settings['extra_event_references']==0 and settings['layout_stages']==[True,True]
    assert (settings['seed'],settings['num_frames'],settings['frame_rate'])==(11,65,24)
    assert [len(x)-1 for x in settings['sigmas']]==[8,3]
    c=next(c for c in read(inputs/'protocol.json')['cases'] if c['key']==receipt['case'])
    record=c['controls'][receipt['arm']]
    files=inputs/c['key']
    assert receipt in read(root/'finished.json')
    assert receipt['prompt']==c['prompt']
    assert sha(files/'first.png')==c['first_sha256']==receipt['first_sha256']
    assert sha(files/record['file'])==record['sha256']==receipt['layout_sha256']
    assert record['original_640_rgb_sha256']==plan['rgb_sha256']
    return dict(layout_768_sha256=record['rgb_sha256'],first_768_sha256=c['first_sha256'],
                sdk_sha256=settings['sdk_sha256'],protocol_sha256=settings['protocol_sha256'])


def preview(path,rgb):
    assert rgb.shape in ((33,480,640,3),(65,480,640,3))
    rate=12*((len(rgb)-1)//32)
    subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
                    '-video_size','640x480','-framerate',str(rate),'-i','pipe:0','-an','-threads','3',
                    '-c:v','libx264','-crf','14','-preset','fast','-movflags','+faststart',
                    '-pix_fmt','yuv420p',str(path)],input=rgb.tobytes(),check=True)
    cap=cv2.VideoCapture(str(path))
    assert (cap.get(3),cap.get(4),cap.get(5),cap.get(7))==(640,480,rate,len(rgb))
    cap.release()
    return rate


def pack(name,series,default):
    dest=OUT/name
    dest.mkdir()
    assets=dest/'media'
    assets.mkdir()
    rows=[]
    conditions=[]
    for filename in series:
        record=read(OUT/filename/'measures.json')
        rows+=record['clips']
        for a in record['clips']:
            if a['control'] not in conditions:
                conditions.append(a['control'])
    cfg=dict(default=default,titles=TITLES,scenes=[],models={})
    metric_names=('source_projection','photo_texture_r','tool_ab','surface_temporal_excess','protected_psnr')
    for i,(key,(food,tool,focus)) in enumerate(zip(KEYS,SCENES,strict=True)):
        folder=assets/str(i)
        folder.mkdir()
        original=HIST/'frozen'/key/'source_original.png'
        image=first(key)
        exact(original,folder/'photo.png')
        case=dict(key=key,food=food,tool=tool,focus=focus,folder=folder.relative_to(dest).as_posix()+'/',
                  source_sha256=sha(original),controls={},videos={})
        target=np.load(OUT/'yield24_links/yield24'/(key+'.npz'))['target']
        assert target.shape==(480,640) and target.dtype==np.bool_
        y,x=np.where(target)
        assert len(x)>500
        case['object']=[int(x.mean()),int(y.mean())]
        border=np.zeros((480,640,4),'uint8')
        contours,_=cv2.findContours(target.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(border,contours,-1,(23,47,37,220),6,lineType=cv2.LINE_AA)
        cv2.drawContours(border,contours,-1,(128,247,174,255),3,lineType=cv2.LINE_AA)
        assert cv2.imwrite(str(folder/'target.png'),border)
        for tag in conditions:
            clip,m=control(key,tag)
            assert np.array_equal(clip[0],image) and m.shape[0] in (33,65)
            # The legacy spoon completely covers the pineapple at 9–11.
            # All viewing windows follow the same projected material centroid,
            # independent of occlusion, at the shared 12 Hz observation times.
            geo=np.load(OUT/'geometry_eval'/(key+'_'+GEOMETRY[tag]+'.npz'))
            g=geo['grid']
            source=(g[0]!=0).any(2)
            assert source.sum()>100 and g.shape==(33,288,384,2)
            xy=(g[:,source].mean(1)+.5)*5/3
            assert np.isfinite(xy).all() and (xy>0).all() and (xy<[640,480]).all()
            centers=np.stack([np.interp(np.linspace(0,32,len(m)),np.arange(33),u) for u in xy.T],1)
            pts=centers.round(1).tolist()
            control_name='plan_'+tag+'.mp4'
            fps=preview(folder/control_name,clip)
            visible_pixels=(m==1).sum((1,2)).tolist()
            case['controls'][tag]=dict(points=pts,visible_pixels=visible_pixels,fps=fps,file=control_name,
                align=display_motion(g[:,source],len(m)),
                rgb_sha256=hashlib.sha256(clip.tobytes()).hexdigest())
        for r in rows:
            if r['case']!=key:
                continue
            model,arm,condition,seed=r['model'],r['arm'],r['control'],r['seed']
            assert arm in TITLES and condition in TITLES
            if model=='a100':
                raw=OUT/'a100'/arm/('with_'+arm)/key/str(seed)
                kind='vace'
            else:
                assert model.startswith('ltx_')
                raw=OUT/model/arm/key/str(seed)
                kind='ltx'
            receipt=read(raw/'complete.json')
            assert receipt['seed']==seed and receipt['case']==key and receipt['arm']==arm
            assert receipt['raw_sha256']==sha(raw/'raw.mp4')
            if kind=='vace':
                assert receipt['layout_sha256']==case['controls'][condition]['rgb_sha256']
                provenance=dict(layout_640_sha256=receipt['layout_sha256'])
            else:
                assert kind=='ltx'
                provenance=check_ltx_link(raw,receipt,case['controls'][condition])
            assert receipt['fps']==case['controls'][condition]['fps']
            assert receipt['frames']==len(case['controls'][condition]['points'])
            configs=cfg['models'].setdefault(kind,[])
            if arm not in configs:
                configs.append(arm)
            uid=kind+'_'+arm+'_'+str(seed)
            assert uid not in case['videos']
            exact(raw/'raw.mp4',folder/(uid+'.mp4'))
            numbers={m:round(float(r[m]),6) for m in metric_names}
            assert np.isfinite(list(numbers.values())).all()
            case['videos'][uid]=dict(file=uid+'.mp4',control=condition,arm=arm,model=kind,origin=model,seed=seed,
                stats=numbers,sha256=receipt['raw_sha256'],provenance=provenance)
        for model,arms in cfg['models'].items():
            for arm in arms:
                assert set(v['seed'] for v in case['videos'].values() if
                           v['model']==model and v['arm']==arm)==({11,23} if model=='vace' else {11})
        assert all(u in cfg['models']['vace'] for u in default)
        cfg['scenes'].append(case)
        print(key,len(case['videos']),'originals,',len(conditions),'controls',flush=True)
    for f in ('index.html','style.css','lab.js'):
        exact(BASE/f,dest/f)
    data=json.dumps(cfg,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (dest/'data.js').write_text('window.PICKUP = '+data+';\n',encoding='utf-8')
    archive={x.relative_to(dest).as_posix():sha(x) for x in dest.rglob('*') if x.is_file()}
    (dest/'sha256.json').write_text(json.dumps(archive,indent=2),encoding='utf-8')
    print('Verified',len(archive),'files',sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>=5
    pack(sys.argv[1],sys.argv[4:],sys.argv[2:4])
