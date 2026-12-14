"""Evaluate new receiver controls at the same post-lift edges; freeze the masks before any inference."""
from measure_receiver_edges import OUT,BASE,read,save,sha,terms,measure,sha256,values,open_media,Path,cv2,np,sys,STOP,FIRST
import tarfile,shutil

D=BASE/'ambient_edges'
RUNS={'ray':'ltx_ray','bed':'ltx_receiver','ambient':'ltx_ambient'}
CASES=['sausage_fork','chicken_fork']


def prepare_vace(entries):
    p=OUT/'vace_ray_input/protocol.json'
    assert sha(p)=='4f4baf0fa4ba6537d7d3834b164e78a1d74005b938afa7799fb6d5c31f6322b4'
    folder=OUT/'vace_ambient_input'
    folder.mkdir()
    pairs=[]
    for key in CASES:
        row,=[q for q in read(p)['pairs'] if q['key']==key]
        a=BASE/'ray1'/key/'control.npz'
        item,=[q for q in entries if q['key']==key]
        b=BASE/item['from_dir']/'control.npz'
        assert sha(a)==row['ray'] and item['prompt']==row['prompt']
        x,y=[np.bitwise_xor.accumulate(np.load(f)['xor'],axis=0) for f in (a,b)]
        assert np.array_equal(x[:31],y[:31])
        lab=np.load(a)['labels']
        assert np.array_equal(lab,np.load(b)['labels'])
        diff=abs(x.astype(np.int16)-y)
        change=diff.any(-1)
        assert change.sum()>0 and not change[(lab!=0)|(lab[0]!=1)].any()
        pairs.append(dict(key=key,ray=sha(a),ambient=sha(b),source=row['source'],prompt=row['prompt'],
                        changed_pixels=int(change.sum()),delta_l1=float(diff.mean())))
        shutil.copyfile(b,folder/(key+'.npz'))
        assert sha(folder/(key+'.npz'))==item['condition_sha']
    save(folder/'protocol.json',dict(parent=sha(p),pairs=pairs))
    tar=folder.with_suffix('.tar')
    with tarfile.open(tar,'x') as f:
        f.add(folder,arcname=folder.name)
    print(tar,sha(tar))


def vace(tag,key,idx):
    job={'ray':'vace_ray','ambient':'vace_ambient'}[tag]
    p=OUT/job/tag/key/'11'
    v=p/'raw.mp4'
    receipt=read(p/'complete.json')
    assert receipt in read(OUT/job/'finished.json') and sha(v)==receipt['raw_sha256']
    pair,=[r for r in read(OUT/'vace_ambient_input/protocol.json')['pairs'] if r['key']==key]
    assert pair[tag]==receipt['control_sha256'] and pair['prompt']==receipt['prompt']
    cap=open_media(v)
    series=[]
    for i in range(STOP):
        ok,x=cap.read()
        assert ok and x.shape==(480,640,3) and x.dtype==np.uint8
        if i>=FIRST:
            series.append(values(x,idx))
    assert not cap.read()[0] and len(series)==17
    cap.release()
    return dict(mean=np.mean(series,axis=0).tolist(),series=np.stack(series).tolist())


def run(mode):
    assert mode in ('controls','ltx','vace')
    entries=read(OUT/'ltx_ambient_input/protocol.json')['cases']
    active={v['key']:v for v in read(BASE/'ambient_admission.json')['rows'] if v['status']=='distinct'}
    assert len(active)==len(entries)>0 and set(CASES)<=set(active)=={v['key'] for v in entries}
    for row in entries:
        assert row['control']['rgb_sha256']==active[row['key']]['scaled'][1]
    p=BASE/'parts_seams/fixed.json'
    old=read(p)['cases']
    cfg=dict(script=sha(Path(__file__)),parent=sha(p),pairs=CASES,inputs=sha(OUT/'ltx_ambient_input/protocol.json'))
    if mode=='controls':
        D.mkdir()
        save(D/'plan.json',cfg)
        prepare_vace(entries)
    assert read(D/'plan.json')==cfg and not (D/(mode+'.json')).exists()
    records={}
    selected=[entry for entry in entries if entry['key'] in CASES] if mode=='vace' else entries
    for entry in selected:
        key=entry['key']
        record,files,idx=terms(key)
        assert record==old[key]
        b=BASE/entry['from_dir']/'control.npz'
        assert sha(b)==entry['condition_sha'] and np.array_equal(np.load(b)['labels'],np.load(files[0])['labels'])
        if mode=='vace':
            row={k:vace(k,key,idx) for k in ('ray','ambient')}
        else:
            ref=read(BASE/'parts_seams'/(mode+'.json'))['cases'][key]
            row={k:ref[k] for k in ('ray','bed')}
            row['ambient']=measure(RUNS['ambient'],key,idx,b,mode)
        print(mode,key,len(idx),{k:round(v['mean'][2],3) for k,v in row.items()},flush=True)
        records[key]=row
    assert len(records)==(2 if mode=='vace' else len(active))
    agg={k:np.mean([r[k]['mean'] for r in records.values()],axis=0).tolist() for k in next(iter(records.values()))}
    print(mode,agg)
    save(D/(mode+'.json'),dict(protocol=sha(D/'plan.json'),cases=records,mean=agg))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    run(sys.argv[1])
