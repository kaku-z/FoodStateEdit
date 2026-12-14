"""Ablation player for earlier contact attempts, underside variants and two additional dev photos."""
from build_balance import BASE,OUT,sha,copy,inspect_movie,open_media,read,save,clip,Image,ImageDraw,label,viewport,crop,NAMES,TYPE,Path,np,cv2,json,sys

DEST=BASE/'parts'
FRAMES=(12,21,26,30,38,46,55,64)


def matched(key,items):
    r=[v['receipt'] for v in items]
    for field in ['seed','prompt','first_sha256','fps','height','width','frames','tiling']:
        assert all(s[field]==r[0][field] for s in r),field
    assert all(s['case']==key and s['seed']==11 for s in r)
    assert len({tuple(s['layout_sha256']) for s in r})==len(r)


def evidence(out,key,source,masks,clips,headings,title):
    d=out/key
    matched(key,clips)
    assert sha(source)==clips[0]['receipt']['first_sha256']
    copy(source,d/'photo.png')
    z=[viewport(masks,i).tolist() for i in range(65)]
    p=Image.open(source).convert('RGB')
    assert p.size==(768,576)
    first=crop(np.asarray(p),np.array(z[0]),352)
    first.save(d/'target.png')
    assert len(clips)==len(headings)>0 and len(clips)<=3
    c=[open_media(out/x['clip']) for x in clips]
    sheet=Image.new('RGB',(1588,84+len(c)*145),'#f5f6f1')
    b=ImageDraw.Draw(sheet)
    label(b,14,12,title+'    /    LTX-2.5  ·  同一首帧、文字、种子与采样设置    /    同一时刻共用预定位置的裁剪框',19)
    for j,t in enumerate(headings):
        label(b,8,128+j*145,t,16)
    for i in range(65):
        for j,cap in enumerate(c):
            ok,x=cap.read()
            assert ok and x.shape==(576,768,3)
            if i in FRAMES:
                px=114+FRAMES.index(i)*184
                if j==0:
                    label(b,px,51,f'f{i}',17)
                sheet.paste(crop(x[...,::-1],np.asarray(z[i]),180),(px,78+j*145))
    for cap in c:
        assert not cap.read()[0]
        cap.release()
    sheet.save(d/'strip.jpg',quality=96,subsampling=0)
    return dict(key=key,title=title,box=z,labels=headings,clips=clips,strip=key+'/strip.jpg')


def pressure():
    out=DEST/'contact'
    out.mkdir(parents=True)
    result=[]
    for r in read(BASE/'balance/runs.json'):
        key=r['key']
        v=r['clips']
        masks=[]
        for item in v:
            p=BASE/'balance'/item['clip']
            assert sha(p)==item['receipt']['raw_sha256']
            copy(p,out/item['clip'])
            masks.append(np.load(BASE/item['path']/'control.npz')['labels'])
        s=evidence(out,key,OUT/'ltx_force_input'/key/'first.png',masks,v,r['labels'],r['title'])
        s.update(angle=r['angle'],forces=r['forces'])
        result.append(s)
        print(key,flush=True)
    assert len(result)==4
    save(out/'data.json',result)


def side():
    out=DEST/'shape'
    out.mkdir(parents=True)
    result=[]
    for r in read(OUT/'ltx_shell_input/protocol.json')['cases']:
        key=r['key']
        arms=('ltx_ray','ltx_shell','ltx_receiver')
        v,masks=zip(*[clip(tag,key,out) for tag in arms],strict=True)
        assert np.array_equal(masks[0],masks[2])
        assert (masks[0]!=masks[1]).any()
        title=NAMES[key.split('_')[0]]+' · 叉取'
        s=evidence(out,key,OUT/'ltx_ray_input'/key/'first.png',masks,v,['已调转角','改背面','改底图'],title)
        s.update(volume=read(BASE/'hidden1'/key/'shape.json')['volume_ratio'],
                 seam={w:read(BASE/'parts_seams'/(w+'.json'))['cases'][key] for w in ('controls','ltx')})
        copy(BASE/'bed_shift1'/key/'f64.png',out/key/'source.png')
        copy(BASE/'hidden1'/key/'preview/pair.jpg',out/key/'shape.jpg')
        result.append(s)
        print(key,flush=True)
    assert len(result)==6
    save(out/'data.json',result)

def additional():
    out=DEST/'more'
    out.mkdir(parents=True)
    rows=read(BASE/'dev_extra/grid/attempts.json')['rows']
    samples={v['key']:v for v in read(OUT/'ltx_extended_input/protocol.json')['cases']}
    assert len(samples)==6 and [r['id'] for r in rows if r['exit_code']==0]==['s07_fork']
    result=[]
    for r in rows:
        key=r['id']
        cond=OUT/'ltx_extended_input'/key
        row=samples[key]
        ok=r['exit_code']==0
        assert r['exit_code']==row['exit_code']
        headings=['只给照片']
        items=[]
        masks=[]
        for arm in ['image_only','planned'] if ok else ['image_only']:
            folder=OUT/'ltx_extended'/arm/key/'11'
            meta=read(folder/'complete.json')
            assert meta in read(OUT/'ltx_extended/finished.json')
            assert meta['arm']==arm and sha(folder/'raw.mp4')==meta['raw_sha256']
            assert meta['first_sha256']==row['first_sha256'] and meta['prompt']==row['prompt']
            if arm=='planned':
                assert meta['layout_sha256']==[sha(cond/'planned.mp4')]
                assert row['archive']==sha(BASE/'dev_extra/grid'/key/'control.npz')
                masks.append(np.load(BASE/'dev_extra/grid'/key/'control.npz')['labels'])
                headings.append('原动作')
            else:
                assert meta['layout_sha256']==[]
            path=key+'/'+arm+'.mp4'
            copy(folder/'raw.mp4',out/path)
            inspect_movie(out/path,768,576)
            items.append(dict(clip=path,receipt=meta))
        if ok:
            item,mask=clip('ltx_ext_turn',key,out)
            headings.append('调整转角')
            items.append(item)
            masks.append(mask)
        if key in sys.argv[2:]:
            assert not ok
            item,mask=clip('ltx_recovered',key,out)
            items.append(item)
            masks.append(mask)
            headings.append('另做修正')
        if not masks:
            assert len(items)==1 and not ok
            m=np.load(BASE/'dev_extra/inputs'/r['sample']/'scene.npz')['target']
            assert m.shape==(480,640) and m.dtype==bool
            masks=[np.broadcast_to(m,(65,480,640))] # fixed crop of source, no inferred movement
        title=dict(s07='炖牛肉',s08='炸鸡')[r['sample']]+' · '+TYPE[r['tool']]
        s=evidence(out,key,cond/'first.png',masks,items,headings,title)
        s.update(first_success=ok,last_line=r['last_line'])
        result.append(s)
        print(key,headings,flush=True)
    save(out/'data.json',result)


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    dict(contact=pressure,shape=side,more=additional)[sys.argv[1]]()
