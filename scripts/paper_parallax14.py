"""Interior correspondence under a matched 3-D path. All inputs are frozen decodes or archived controls."""
import ablation_flat_contrast as flat
from paper_contour14 import controls,book,FRAMES,ARMS
from paper_effects14 import P,ROOT,ACTIONS,SETS,np,cv2,Path,sys,sha,read,decode,estimate,dumpcsv,save

PROTOCOL='bfef487b9366305b43b17c6ea6c0654f6f794e89010263e944de1ccb01c79031'
NUMERIC=('C','J_PP','J_PS','J_SP','J_SS','W','W_control','W_static','adv_plane','adv_solid','own_gap')

def verify(k,data):
    folder=P/'flat/controls2'/k
    meta=read(folder/'complete.json')
    assert meta['pose_sha256']==sha(folder/'motion.npz') and meta['plane_sha256']==sha(folder/'plane.npz')
    plane=np.load(folder/'plane.npz',allow_pickle=False)
    M=np.load(folder/'motion.npz',allow_pickle=False)['material_poses_camera']
    K=data['K']
    assert M.shape==(65,4,4) and np.array_equal(K,plane['K'])
    X=data['full_xyz']
    d=1./X[:,2]
    rays=X*d[:,None]
    dp=rays@plane['q']
    assert min(d.min(),dp.min())>0 and abs(plane['anchor']@plane['q']-1)<1e-10
    assert np.max(abs(rays/dp[:,None]-data['flat_xyz']))<1.e-9
    trace=[]
    for it,t in enumerate(FRAMES):
        l=K@M[t,:3,:3]@rays.T
        m=K@M[t,:3,3:]
        a=l[2]+d*m[2]
        b=l[2]+dp*m[2]
        assert min(a.min(),b.min())>0
        delta=(d-dp)*(m[:2]*l[2]-l[:2]*m[2])/(a*b)
        pp,ps=data['uv'][:,it]
        err=abs(delta.T-(ps-pp)).max()
        assert err<1.e-7,(k,t,err)
        trace.append(dict(key=k,frame=t,points=len(d),rms_px=float(np.sqrt((delta**2).sum(0).mean())),max_error_px=float(err)))
    return trace

def usable(data,src,it):
    t=FRAMES[it]
    uv=data['uv'][:,it]
    i,j=data['i'],data['j']
    g=data['guarded'][:,it]
    d2=((uv[:,i]-uv[:,j])**2).sum(2)
    common=(g[:,i]&g[:,j]&(d2>=4.)&(d2<=data['max_dist2'])).all(0)
    mask=(src[0][1][t]==1)&(src[1][1][t]==1)
    inside=cv2.erode(mask.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    x,y=np.floor(uv-.5).astype(np.int64).transpose(2,0,1)
    assert x.min()>=0 and y.min()>=0 and x.max()<639 and y.max()<479
    both=(inside[y,x]&inside[y+1,x]&inside[y,x+1]&inside[y+1,x+1]).all(0)
    return data['weight']*(common&both[i]&both[j])

def cross(images,uv,ref,w):
    i,j,sign,_,_=ref
    # Same pixel centres and bilinear reads as visible_contrast.response at shift (0,0).
    matrix=[]
    for im in images:
        p=uv*(im.shape[1]/640.)-.5
        assert (p>=0).all() and (p<[im.shape[1]-1,im.shape[0]-1]).all()
        y=flat.st.map_coordinates(flat.st.grey(im),p[...,::-1].transpose(2,0,1),order=1)
        diff=y[:,j]-y[:,i]
        matrix.append((np.sign(diff)*(abs(diff)>=3))@(sign*w))
    (pp,ps),(sp,ss)=matrix
    value=.5*((pp-ps)+(ss-sp))
    assert abs(value)<=2*w.sum()+1.e-9
    return float(value),*(float(x) for x in (pp,ps,sp,ss))

def run(model,out):
    assert __debug__ and sha(ROOT/'docs/PICKUP_INTERNAL_PARALLAX_20261214.md')==PROTOCOL
    assert not out.exists()
    rec=book(model)
    clips=[];frames=[];rays=[]
    for k in ACTIONS:
        src=list(controls(k))
        data=flat.load_tracks(k)
        assert tuple(data['arms'])==ARMS and tuple(data['frames'])==FRAMES
        ref=tuple(data[j] for j in flat.REF_NAMES)
        rays.extend(verify(k,data))
        support=[]
        for it,t in enumerate(FRAMES):
            w=usable(data,src,it)
            uv=data['uv'][:,it]
            control=cross([row[0][t] for row in src],uv,ref,w)[0]
            support.append((w,uv,control))
        assert sum(w.sum() for w,_,_ in support)>0,k
        for seed in SETS[model]:
            inputs=[rec[k,seed,a] for a in ARMS]
            assert all(sha(ROOT/r['raw'])==r['sha'] for r in inputs)
            videos=[decode(ROOT/r['raw'],model,False) for r in inputs]
            rows=[]
            for t,(w,uv,control) in zip(FRAMES,support,strict=True):
                W,pp,ps,sp,ss=cross([x[t] for x in videos],uv,ref,w)
                static=cross([x[0] for x in videos],uv,ref,w)[0]
                rows.append(dict(model=model,key=k,seed=seed,frame=t,pairs=int(np.count_nonzero(w)),
                                 C=float(w.sum()),J_PP=pp,J_PS=ps,J_SP=sp,J_SS=ss,W=W,W_control=control,
                                 W_static=static,adv_plane=pp-ps,adv_solid=ss-sp,own_gap=ss-pp))
            frames.extend(rows)
            clips.append(dict(model=model,key=k,photo=k.split('_')[0],seed=seed,
                        raw_plane=inputs[0]['sha'],raw_solid=inputs[1]['sha'],zero_frames=sum(r['pairs']==0 for r in rows),
                        **{m:float(np.mean([r[m] for r in rows])) for m in NUMERIC}))
        del src,videos
        print(k,'processed',len(clips),flush=True)
    assert len(clips)==10*len(SETS[model]) and len(frames)==35*len(clips) and len(rays)==350
    summary=[]
    for m in NUMERIC:
        a,b,c=estimate([(r['photo'],r['key'],r[m]) for r in clips])
        assert a['photos']==6 and a['actions']==10
        summary.append(dict(model=model,measure=m,**a,**b,**c))
        print(m,*(round(a[x],6) for x in ('photo_mean','interval025','interval975','positive_rows')))
    out.mkdir(parents=True)
    for fname,rows in [('rays',rays),('clips',clips),('frames',frames),('statistics',summary)]:
        dumpcsv(out/(fname+'.csv'),rows)
    save(out/'complete.json',dict(model=model,protocol=PROTOCOL,script=sha(Path(__file__)),
        peak_residual_px=max(r['max_error_px'] for r in rays),zero_frames=sum(r['zero_frames'] for r in clips),
        files={f.name:sha(f) for f in out.glob('*.csv')}))

if __name__=='__main__':
    _,name,tag=sys.argv
    assert name in SETS and tag.isalnum()
    run(name,P/'parallax'/tag)
