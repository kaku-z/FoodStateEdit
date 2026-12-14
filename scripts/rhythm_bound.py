"""Same frozen observer for the f64 continuous-duration follow-up, with its own input records."""
from rhythm_decoded import (T,OUT,DEST,LOCK,CLOCKS,read,save,utc,sha,Path,cv2,np,sys,roster,
    target,codebook,inventory,path_for,measure,match,bias)
from rhythm_decoded_media import HW


def bound_manifest(row):
    key=row['key']
    tag='ltx_bound'
    src=OUT/(tag+'_input')
    layout=src/key/'planned.mp4'
    first=src/key/'first.png'
    p=OUT/tag/'planned'/key/'11'/'raw.mp4'
    meta=read(p.with_name('complete.json'))
    item,=[r for r in read(src/'protocol.json')['cases'] if r['key']==key]
    assert item['from_dir']=='beat3/'+key
    assert meta['case']==key and meta['arm']=='planned' and meta['seed']==11
    assert (meta['frames'],meta['fps'],meta['height'],meta['width'])==(65,24,*HW)
    assert meta['raw_sha256']==sha(p) and meta['reference_videos']==1
    assert meta['first_sha256']==item['first_sha256']==sha(first)
    assert meta['layout_sha256']==[item['control']['sha256']]==[sha(layout)]
    assert meta['prompt']==item['prompt']
    control=T/item['from_dir']
    report=read(control/'complete.json')
    assert item['condition_sha']==report['control_sha256']==sha(control/'control.npz')
    assert report['request']==row['identity'] and report['tool']==row['kind']
    return dict(raw=p.relative_to(OUT).as_posix(),raw_sha256=sha(p),receipt=sha(p.with_name('complete.json')),
                first=meta['first_sha256'],prompt=meta['prompt'],condition=item['condition_sha'],
                protocol=sha(src/'protocol.json'),folder=item['from_dir'],
                layout=layout.relative_to(OUT).as_posix(),layout_sha256=sha(layout))


def bound_reference(row,src):
    # The input trace is only opened after saving the two sets of decoded measurements.
    path=T/'beat3'/row['key']/'orientation.json'
    ctl=read(path)
    prefix='new'
    digest=sha(T/src['folder']/'motion.npz')
    assert ctl['new_sha256']==digest
    clocks={}
    for j in CLOCKS:
        x=ctl[f'fixed{j}_{prefix}']
        d=np.array(x['motion_R'][:15])
        assert d.shape==(15,) and np.isfinite(d).all() and d[-1]>.25
        assert np.max(abs(d[[2,5,10,14]]/d[-1]-x['fraction']))<1.e-9
        h=np.array([x['onset'],x['half']])*24
        assert np.max(abs(h-np.rint(h)))<1.e-9
        onset,half=np.rint(h).astype(int).tolist()
        clocks[str(j)]=dict(onset=onset,half=half,displacement_R=d.tolist(),fraction=x['fraction'])
    return dict(status='reference',clocks=clocks,motion_sha256=digest,orientation_sha256=sha(path))


def run(name):
    lock=read(LOCK)
    assert lock['protocol']==codebook()
    baseline=DEST/lock['old']
    assert inventory(baseline)==lock['old_inventory'] and baseline.parent==DEST
    assert [r['key'] for r in read(T/'beat3/plan.json')['cases']]==[r['key'] for r in roster()]
    folder=path_for(name)
    folder.mkdir()
    save(folder/'start.json',dict(utc=utc(),arm='bound',code=sha(Path(__file__)),
         plan=sha(T/'beat3/plan.json'),lock_sha256=sha(LOCK)))
    rows=[]
    panels={'raw':[],'layout':[]}
    for r in roster():
        src=bound_manifest(r)
        q=dict(key=r['key'],source=src,radius_px=target(r)[1])
        for kind in panels:
            q[kind],image=measure(folder,r,src,kind)
            panels[kind].append(image)
        q['geometry']=bound_reference(r,src)
        rows.append(q)
        print(q['key'],q['raw']['status'],q['raw']['flags'] if q['raw']['status']=='observed' else q['raw']['reasons'],flush=True)
    for k,v in panels.items():
        assert cv2.imwrite(str(folder/(k+'.jpg')),np.vstack(v),[cv2.IMWRITE_JPEG_QUALITY,95])
    paired=match(rows,folder,baseline)
    paired['raw_bound_minus_old']=paired.pop('raw_beat_minus_old')
    record=dict(arm='bound',utc=utc(),protocol=lock['protocol'],cases=rows,bias=bias(rows),old=baseline.name,
                paired=paired,columns=read(baseline/'summary.json')['columns'])
    assert codebook()==lock['protocol']
    save(folder/'summary.json',record)
    save(folder/'done.json',dict(utc=utc(),summary_sha256=sha(folder/'summary.json')))


if __name__=='__main__':
    assert len(sys.argv)==2 and __debug__
    run(sys.argv[1])
