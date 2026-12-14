"""Run the same frozen CoTracker3 measurement on the new backends."""
from paper_tracker14 import (ROOT, TRACK, LOCK, positions, card, read, save, sha,
        cv2, torch, sys, time, os, np, cotracker, Path, CoTrackerPredictor)
from paper_crossframes14 import frames,NAMES,LENGTH,tasks

def inputs(groups):
    lock=ROOT/'p14v/lock.json'
    assert sha(lock)==LOCK and len(groups)==len(set(groups))>0
    spec=read(lock)
    assert sha(ROOT/'p14v/protocol.json')=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
    jobs=[]
    for tag in groups:
        model=NAMES[tag]
        index=tasks(spec['table'],tag)
        folder=ROOT/(tag+'_out')
        a=read(folder/'settings.json')
        assert a['protocol']==sha(ROOT/'p14v/protocol.json') and a['common']==sha(ROOT/'paper_addons14.py')
        assert '\nexit=0 ' in (ROOT/(tag+'.log')).read_text()
        for r,q in zip(read(folder/'finished.json'),a['tasks'],strict=True):
            assert q==index.pop((r['case'],r['arm'])) and q['seed']==r['seed']==11 and q['prompt']==r['prompt']
            src=folder/q['arm']/q['key']/'11/raw.mp4'
            assert sha(src)==r['raw_sha256'] and r['frames']==LENGTH[model] and r['fps']==24
            assert r==read(src.parent/'complete.json')
            jobs.append((dict(q,model=model),src,r['raw_sha256']))
        assert not index
    assert len(jobs)>0
    return jobs,spec['measure']['sites']

@torch.inference_mode()
def main(dest,groups):
    assert __debug__ and ROOT==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==ROOT/'runtime_cache/tmp'
    assert torch.__version__=='2.4.0+cu121' and cv2.__version__=='4.12.0'
    assert sha(Path(cotracker.predictor.__file__))=='783536d6c77790fa6c8e005f2df1d6bd4f0d8955c2c67d464bfb4e64d366375f'
    w=TRACK/'scaled_offline.pth'
    assert sha(w)=='2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834'
    assert dest.isalnum() and dest.startswith('ct14')
    jobs,sites=inputs(groups)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    print('inputs',groups,len(jobs),flush=True)
    model=CoTrackerPredictor(checkpoint=None,window_len=60,v2=False)
    model.model.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'),strict=True)
    if dest=='ct14preflight':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
        for g in groups:
            entry=next(t for t in jobs if t[0]['model']==NAMES[g])
            img=frames(entry[1],entry[0]['model'])
        print('CPU validated',img.shape,positions(sites['broccoli']).shape,model.interp_shape,flush=True)
        return
    out=ROOT/dest
    out.mkdir()
    name=os.environ['CUDA_VISIBLE_DEVICES']
    assert name.startswith('GPU-') and ',' not in name
    busy,use,temp=card(name)
    print('GPU',name,busy,use,temp,flush=True)
    assert busy<10 and use==0 and temp<55 and torch.cuda.device_count()==1
    torch.manual_seed(11)
    model=model.eval().cuda()
    save(out/'settings.json',dict(groups=groups,lock=LOCK,torch=torch.__version__,opencv=cv2.__version__,
         predictor=sha(Path(cotracker.predictor.__file__)),weights=sha(w),source=sha(ROOT/"paper_tracker14.py"),reader=sha(ROOT/"paper_crossframes14.py"),script=sha(Path(__file__)),gpu=name,resize=model.interp_shape))
    rows=[]
    for i,(q,p,digest) in enumerate(jobs):
        start=time.monotonic()
        image=frames(p,q['model'])
        video=torch.from_numpy(image).permute(0,3,1,2)[None].float().cuda()
        key='broccoli' if q['part']=='choice' else q['key'].split('_')[0]
        xy=positions(sites[key])
        queries=torch.from_numpy(np.column_stack((np.zeros(75,np.float32),xy)))[None].cuda()
        assert video.device==queries.device==next(model.parameters()).device and video.dtype==queries.dtype==torch.float32
        assert video.shape==(1,65,3,480,640) and queries.shape==(1,75,3)
        temp=card(name)[2]
        while temp>73:
            assert temp<=85 and time.monotonic()-start<300
            time.sleep(3)
            temp=card(name)[2]
        pos,seen=model(video,queries=queries)
        assert pos.device==seen.device==video.device and pos.dtype==torch.float32 and seen.dtype==torch.bool
        assert pos.shape==(1,65,75,2) and seen.shape==(1,65,75) and torch.isfinite(pos).all()
        assert seen[0,0].all() and torch.max(abs(pos[0,0]-queries[0,:,1:]))<.001
        t=pos[0].cpu().numpy();s=seen[0].cpu().numpy()
        result=out/(str(i)+'.npz')
        with result.open('xb') as f: np.savez_compressed(f,xy=xy,tracks=t,visible=s)
        row=dict(task=q,raw=p.relative_to(ROOT).as_posix(),raw_sha256=digest,file=result.name,sha=sha(result),
             slots=s.size,seen=int(s.sum()),visible_items=int(s[55:,:27].sum()),elapsed=time.monotonic()-start)
        rows.append(row)
        print('complete',i,q['arm'],q['key'],q['seed'],'late_visible',row['visible_items'],'/270',round(row['elapsed'],2),flush=True)
    assert len(rows)==len(jobs)
    save(out/'finished.json',rows)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
