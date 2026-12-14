"""Recover camera-space landmarks from the existing clock experiment. No GPU or generated videos."""
from clock_limit import OBS,T,current,plans,read,save,sha,sys,np,Path,derive_path,lower,time_polynomial,action,cv2
import clock_limit
from paper_effects14 import P,ROOT,ACTIONS
import scipy

def extract(dest):
    assert __debug__ and not dest.exists()
    policy=ROOT/'docs/PICKUP_SCREEN_BOUND_20261214.md'
    assert sha(policy)=='7a8bdae5ff064778e40961ef6ed376319d7382e95f3dfc3efbac15bf573c72c2'
    seed=T/'clock_bound1/energy.json'
    assert sha(seed)=='226934b5c0f28d1f50be2385a4195ce4a82df45d759d0169177be3ccd5f6a90c'
    r=read(seed)
    assert r['input_sha256']==sha(OBS) and sha(Path(clock_limit.__file__))==r['script']
    real=read(OBS)['real']['attach']
    assert real['shape_n']==5 and len(real['complete_keys'])==5
    d=np.array(real['median_R'])
    assert d.shape==(4,) and (np.diff(d)>0).all()
    cv2.setNumThreads(1)
    dest.mkdir(parents=True)
    rows=[]
    refs=list(plans())
    assert [x['key'] for x in refs]==ACTIONS[:8] and len(refs)==8
    for ref,v in zip(refs,r['rows'],strict=True):
        key=v['key']
        assert key==ref['key'] and np.array_equal(v['aim'],d)
        cam,path,theta,offs,distance,poses=derive_path(ref,dest)
        assert sha(dest/key/'request.json')==sha(seed.parent/key/'request.json')
        s=np.array(v['phase'])
        assert np.max(np.abs([distance(t) for t in s]-d))<1e-8
        q=poses(s)
        x=poses(np.array([0.,1.]))
        K=cam['K']
        assert K.shape==(3,3) and np.array_equal(K[2],[0,0,1]) and K[0,0]>0 and K[1,1]>0
        assert q.shape==(4,2,3) and x.shape==(2,2,3) and q[:,:,2].min()>0 and x[:,:,2].min()>0
        integrated=action(cam,path,theta,offs,time_polynomial(np.ones(12)),64)
        assert np.allclose(integrated,v['old_integrated'],rtol=1.e-9,atol=1.e-9)
        for length in [32,36]:
            nominal=lower(q,np.array([2.,5.,10.,14.])/length,x)
            ratios=np.sqrt(nominal/integrated)*(30./length)**3
            assert max(abs(ratios-v['bounds'][str(length)]['fit']))<1e-8
        rows.append(dict(key=key,angles=theta.tolist(),calibration=K.tolist(),begin_end=x.tolist(),
                         marks=q.tolist(),anchor=s.tolist(),old_energy=integrated.tolist(),prior=v['bounds'],
                         radius=float(np.sqrt(np.load(Path(ref['src'])/'scene.npz')['target'].sum()/np.pi))))
        print(key,'geometry and four-waypoint bound matched',flush=True)
    save(dest/'rays.json',dict(archive=sha(seed),real=sha(OBS),protocol=sha(policy),code=sha(Path(__file__)),scipy=scipy.__version__,
        landmarks=[2,5,10,14],time_s=real['median_time_s'],medians=real['median_R'],fractions=real['median_fraction'],
        samples=real['complete_keys'],records=rows))
    print(sha(dest/'rays.json'),flush=True)

if __name__=='__main__':
    assert sys.argv[1].isalnum()
    extract(P/'screen'/sys.argv[1])
