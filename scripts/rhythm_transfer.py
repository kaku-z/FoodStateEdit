"""Use the same frozen optical measurements on the four transfer requests."""
from rhythm_bound import (T,OUT,LOCK,read,save,utc,sha,Path,cv2,np,sys,codebook,target,measure,match,bias,path_for,HW,CLOCKS)
# Both treatments use the pre-existing observer and frozen source roster.
from intervention_cases import DEST,evidence,clip,copy


def plan(group):
    idx=read(T/group/'plan.json')
    assert idx['parameters']==sha(T/'continuous1/clock36.json')
    assert idx['code']==sha(Path(__file__).with_name('transfer_density.py'))
    assert idx['adaptation']==sha(Path(__file__).with_name('phase_density.py'))
    tags={'s07_fork':('ltx_ext_turn','ltx_clock_food'),'s08_fork':('ltx_extra_fix','ltx_clock_food'),
          'potato_spoon':('ltx_coupled','ltx_clock_spoon'),'pineapple_spoon':('ltx_coupled','ltx_clock_spoon')}
    rows=[]
    for r in idx['cases']:
        k=r['key']
        folder=Path(r['src'])
        assert folder.is_relative_to(T)
        identity=read(folder/'identity.json')
        assert all(sha(folder/p)==v for p,v in identity.items())
        assert read(T/group/k/'request.json')==read(Path(r['reference'])/'request.json')
        rows.append(dict(key=k,src=folder.relative_to(T).as_posix(),identity=identity,ref=Path(r['reference']).relative_to(T).as_posix(),tags=tags[k]))
    assert len(rows)==4 and set(tags)=={r['key'] for r in rows}
    return rows


def receipt(row,index,group):
    key=row['key']
    tag=row['tags'][index]
    src=OUT/(tag+'_input')
    layout=src/key/'planned.mp4'
    first=src/key/'first.png'
    p=OUT/tag/'planned'/key/'11'/'raw.mp4'
    meta=read(p.with_name('complete.json'))
    item,=[r for r in read(src/'protocol.json')['cases'] if r['key']==key]
    assert item['from_dir']==[row['ref'],group+'/'+key][index]
    assert meta['case']==key and meta['arm']=='planned' and meta['seed']==11
    assert (meta['frames'],meta['fps'],meta['height'],meta['width'])==(65,24,*HW)
    assert meta['raw_sha256']==sha(p) and meta['reference_videos']==1
    assert meta['first_sha256']==item['first_sha256']==sha(first)
    assert meta['layout_sha256']==[item['control']['sha256']]==[sha(layout)]
    assert meta['prompt']==item['prompt']
    cond=T/item['from_dir']
    report=read(cond/'complete.json')
    assert item['condition_sha']==report['control_sha256']==sha(cond/'control.npz')
    assert report['request']==row['identity']
    return dict(raw=p.relative_to(OUT).as_posix(),raw_sha256=sha(p),receipt=sha(p.with_name('complete.json')),
                first=meta['first_sha256'],prompt=meta['prompt'],condition=item['condition_sha'],
                protocol=sha(src/'protocol.json'),folder=item['from_dir'],
                layout=layout.relative_to(OUT).as_posix(),layout_sha256=sha(layout))


def analyze(group,name):
    lock=read(LOCK)
    assert lock['protocol']==codebook()
    source=plan(group)
    root=path_for(name)
    root.mkdir()
    save(root/'start.json',dict(utc=utc(),observer=sha(LOCK),file=sha(Path(__file__)),plan=sha(T/group/'plan.json')))
    for idx,version in enumerate(['old','bound']):
        folder=root/version
        folder.mkdir()
        rows=[]
        panels={'raw':[],'layout':[]}
        for r in source:
            src=receipt(r,idx,group)
            q=dict(key=r['key'],source=src,radius_px=target(r)[1])
            for field in panels:
                q[field],image=measure(folder,r,src,field)
                panels[field].append(image)
            trace=read(T/group/r['key']/'orientation.json')
            assert trace[['old_sha256','new_sha256'][idx]]==sha(T/src['folder']/'motion.npz')
            g={}
            for j in CLOCKS:
                w=trace[f'fixed{j}_'+['prior','new'][idx]]
                onset,half=np.rint(24*np.asarray([w['onset'],w['half']])).astype(int).tolist()
                g[str(j)]=dict(onset=onset,half=half,displacement_R=w['motion_R'][:15],fraction=w['fraction'])
            q['geometry']=dict(status='reference',clocks=g)
            rows.append(q)
            print(version,r['key'],q['raw']['status'],flush=True)
        for k,frames in panels.items():
            assert cv2.imwrite(str(folder/(k+'.jpg')),np.vstack(frames),[cv2.IMWRITE_JPEG_QUALITY,96])
        save(folder/'summary.json',dict(cases=rows,bias=bias(rows)))
    pairs=match(rows,root/'bound',root/'old')
    pairs['raw_bound_minus_old']=pairs.pop('raw_beat_minus_old')
    save(root/'pairs.json',pairs)


def publish(group):
    rows=plan(group)
    out=DEST/'transfer'
    out.mkdir()
    titles={'potato_spoon':'土豆角 · 勺托','pineapple_spoon':'菠萝 · 勺托','s07_fork':'炖牛肉 · 叉取','s08_fork':'炸鸡 · 叉取'}
    report=[]
    for row in rows:
        k=row['key']
        v,m=zip(*[clip(t,k,out) for t in row['tags']],strict=True)
        assert (m[0]!=m[1]).any()
        new=T/group/k
        source=OUT/(row['tags'][0]+'_input')/k/'first.png'
        q=evidence(out,k,source,m,v,['原节奏','按路径限制起步和收尾'],titles[k])
        res=read(new/'continuous.json')
        ratio=res['maxima'][3]
        q['info']=['f30 出发 · f60 停止',f'时间调整保留 {res["eta"]:.1%} · 急动度比值上限 {ratio:.3f}']
        copy(new/'control.jpg',out/k/'controls.jpg')
        report.append(q)
    save(out/'data.json',report)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    analyze(*sys.argv[1:])
    publish(sys.argv[1])
