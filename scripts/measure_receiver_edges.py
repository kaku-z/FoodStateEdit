"""Visible boundaries of the removed bite. Locked on layout before decoding new arms."""
from build_balance import OUT,BASE,read,save,sha,open_media,Path,cv2,np,sys
from hashlib import sha256

FIRST=48
STOP=65
ARMS=dict(ray='ltx_ray',shell='ltx_shell',bed='ltx_receiver')
ROI=dict(early=FIRST,stop=STOP,step=2,clearance=5,reference_band=4)
DEST=BASE/'parts_seams'


def indices(mask,labels):
    # Orient every edge into the target. Measure 2 px across, compared to 2 px steps either side.
    forbidden=np.logical_or.reduce([v[FIRST-1:].any(axis=0) for v in labels])
    ok=cv2.dilate(forbidden.astype('uint8'),np.ones((11,11),np.uint8))==0
    hh,ww=mask.shape
    assert (hh,ww)==(480,640)
    all_edges=[]
    yy,xx=np.where(mask)
    for dx,dy in [(0,-1),(1,0),(-1,0),(0,1)]:
        u=xx[:,None]+dx*np.arange(-4,4)
        v=yy[:,None]+dy*np.arange(-4,4)
        keep=(u.min(1)>=0)&(v.min(1)>=0)&(u.max(1)<ww)&(v.max(1)<hh)
        uv=v[keep]*ww+u[keep]
        m=mask.ravel()[uv]
        clean=ok.ravel()[uv].all(1)&(~m[:,:4]).all(1)&m[:,4:].all(1)
        all_edges.append(uv[clean])
    idx=np.concatenate(all_edges)
    assert len(idx)>24,len(idx)
    return idx


def values(img,idx):
    assert img.shape==(480,640,3) and img.dtype==np.uint8
    x=img.reshape(-1,3)[idx].astype('float64')
    # Average phases, L1 per color channel, no luminance normalization.
    d=abs(x[:,2:]-x[:,:-2]).mean(-1).reshape(len(idx),3,2).mean(-1)
    across=d[:,1].mean()
    surround=d[:,[0,2]].mean()
    return np.array([across,surround,across-surround])


def terms(key):
    setups=[]
    for job in ARMS.values():
        cond=OUT/(job+'_input')
        rec,=[r for r in read(cond/'protocol.json')['cases'] if r['key']==key]
        d=BASE/rec['from_dir']
        file=d/'control.npz'
        assert sha(file)==read(d/'complete.json')['control_sha256']==rec['condition_sha']
        setups.append(file)
    lab=[np.load(p)['labels'] for p in setups]
    assert np.array_equal(lab[0],lab[2])
    mask=lab[0][0]==1
    assert all(np.array_equal(m[0]==1,mask) for m in lab)
    idx=indices(mask,lab)
    return dict(N=len(idx),digest=sha256(idx.tobytes()).hexdigest(),hashes=[sha(p) for p in setups]),setups,idx


def measure(job,key,idx,setup,mode):
    seq=[]
    if mode=='controls':
        rgb=np.bitwise_xor.accumulate(np.load(setup)['xor'],axis=0)
        for img in rgb[FIRST:]:
            seq.append(values(img,idx))
    else:
        assert mode=='ltx'
        d=OUT/job/'planned'/key/'11'
        assert read(d/'complete.json')['raw_sha256']==sha(d/'raw.mp4')
        cap=open_media(d/'raw.mp4')
        for i in range(STOP):
            ok,x=cap.read()
            assert ok and x.shape==(576,768,3)
            if i>=FIRST:
                seq.append(values(cv2.resize(x,(640,480),interpolation=cv2.INTER_AREA),idx))
        assert not cap.read()[0]
        cap.release()
    assert len(seq)==17
    return dict(mean=np.mean(seq,axis=0).tolist(),series=np.stack(seq).tolist())


def main(mode):
    assert mode in ('controls','ltx')
    if mode=='controls':
        DEST.mkdir()
    keys=[r['key'] for r in read(OUT/'ltx_receiver_input/protocol.json')['cases']]
    assert len(keys)==6 and len(set(keys))==6
    data={k:terms(k) for k in keys}
    protocol=dict(script=sha(Path(__file__)),roi=ROI,frames=list(range(FIRST,STOP)),arms=ARMS,
                  columns=['across','alongside','excess'],cases={k:r[0] for k,r in data.items()})
    if mode=='controls':
        save(DEST/'fixed.json',protocol)
    else:
        assert protocol==read(DEST/'fixed.json')
    dest=DEST/(mode+'.json')
    assert not dest.exists()
    records={}
    for k,(_,paths,idx) in data.items():
        row={tag:measure(job,k,idx,path,mode) for (tag,job),path in zip(ARMS.items(),paths,strict=True)}
        records[k]=row
        print(k,len(idx),[np.round(a['mean'],2).tolist() for a in row.values()],flush=True)
    aggregate={tag:np.mean([row[tag]['mean'] for row in records.values()],axis=0).tolist() for tag in ARMS}
    save(dest,dict(protocol=sha(DEST/'fixed.json'),cases=records,aggregate=aggregate))
    print(aggregate)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    main(sys.argv[1])
