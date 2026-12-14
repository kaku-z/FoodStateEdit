"""Decode-only observation of the endpoint-matched LTX pair."""
from paper_tracker14 import (ROOT, TRACK, LOCK, positions, card, read, save, sha, frames,
        cv2, torch, sys, time, os, np, cotracker, Path, CoTrackerPredictor)
def inputs(groups):
    assert groups==['p14e'] and sha(ROOT/'p14s/lock.json')==LOCK
    spec=read(ROOT/'p14s/lock.json')
    folder=ROOT/'p14e_out'
    cfg=read(folder/'settings.json')
    src=folder/'conditions/protocol.json'
    assert cfg['input']=='p14e' and cfg['guide_frames']==[-1,0,64] and cfg['protocol_sha256']==sha(src)
    protocol=read(src)
    assert protocol['lock']==LOCK and protocol['policy']==sha(ROOT/'PICKUP_ENDPOINT_20261214.md')
    assert cfg['script_sha256']==sha(ROOT/'paper_endpoint14.py')
    assert '\nexit=0 ' in (ROOT/'p14e.log').read_text()
    jobs=[]
    for q,r in zip(protocol['tasks'],read(folder/'finished.json'),strict=True):
        p=folder/q['arm']/q['key']/str(q['seed'])/'raw.mp4'
        assert r['seed']==q['seed']==11 and r['prompt']==q['prompt'] and r['case']==q['key'] and r['arm']==q['arm']
        assert len(r['layout_sha256'])==r['reference_videos']==int(q['arm']=='end_plan')
        assert r['first_sha256']==sha(ROOT/q['photo_path']/'first.png')
        assert r['end_sha256']==sha(folder/'conditions'/(q['key']+'.png'))
        assert sha(p)==r['raw_sha256'] and r==read(p.parent/'complete.json')
        jobs.append((q,p,r['raw_sha256']))
    assert len(jobs)==26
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
        img=frames(jobs[0][1],jobs[0][0]['model'])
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
         predictor=sha(Path(cotracker.predictor.__file__)),weights=sha(w),source=sha(ROOT/"paper_tracker14.py"),script=sha(Path(__file__)),gpu=name,resize=model.interp_shape))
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
