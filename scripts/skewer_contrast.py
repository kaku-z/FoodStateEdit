"""Control-only paired fixed-photo Census diagnostic. Never accesses inferred video."""
import argparse
from hashlib import sha256
from skewer_core import T, Path, jobs, read, save, sha, load, np, cv2, os
from skewer_solve import check_group, verify_files
from carry_contrast import control, track, report
import visible_contrast as vc
import surface_trace as st
import numba

# A legacy transitive import updates the environment after Numba has initialised.
# Verify the active private cache and restore the process-local variable.
assert Path(numba.config.CACHE_DIR).resolve()==(T/'skewer_c').resolve()
os.environ['NUMBA_CACHE_DIR']=str(T/'skewer_c')


def assessment(row):
    out = report(row,summary=True)
    for r in (out,out['shifts']):
        for field,rename in [('baseline','coupled1'),('carry','skewer'),('carry_only','skewer_only'),
                             ('minus_baseline_only','minus_coupled1_only')]:
            r[rename]=r.pop(field)
    return out


def compare(job,folder):
    key = job['key']
    src = Path(job['src'])
    original,new = T/'coupled1'/key,folder/key
    keys,data = st.scene(src)
    photo = load(src/'scene.npz')['photo']
    ref,den = vc.denominator(photo,data)
    den['raw_photo_sha256']=sha256(photo).hexdigest()
    den['points_sha256']=sha256(data[-2].tobytes()).hexdigest()
    assert (vc.response(photo,st.project(data[-2],data[0]),ref)[0]==1).all()
    rec0,a,lab0 = control(original,keys,'fork',photo,28)
    rec1,b,lab1 = control(new,keys,'fork',photo,28)
    old_motion = Path(job['carry'])
    assert rec1['parent']==rec0['parent']==job and rec0['receiver']==rec1['receiver']
    assert rec1['prior_sha256']==rec0['control_sha256']
    assert rec1['orientation']==sha(new/'orientation.json')
    assert read(new/'orientation.json')['old_sha256']==rec0['pose_sha256']
    assert np.array_equal(lab0[0],lab1[0]) and not np.array_equal(lab0[28:],lab1[28:])
    assert np.array_equal(load(old_motion/'motion.npz')['material_poses_camera'],
                          load(new/'motion.npz')['material_poses_camera'])
    tr0 = track(data,old_motion,rec0['pose_sha256'],lab0,28)
    tr1 = track(data,new,rec1['pose_sha256'],lab1,28)
    uv,active,guarded = [np.stack(x) for x in zip(tr0,tr1,strict=True)]
    assert np.array_equal(uv[0],uv[1]) and len(uv[0])==35
    digest = sha256()
    rows = [vc.measure(ref,uv[:,k],active[:,k],guarded[:,k],[a[t],b[t]],digest)
            for k,t in enumerate(st.FRAMES)]
    aliases = ('coupled1','skewer')
    fingerprints = {name:dict(control=rec['control_sha256'],motion=rec['pose_sha256'])
                    for name,rec in zip(aliases,[rec0,rec1],strict=True)}
    exact = [dict(frame=t,**assessment(row)) for t,row in zip(st.FRAMES,rows,strict=True)]
    values = dict(mean=assessment(vc.mean(rows)),late=assessment(vc.mean(rows[-10:])),terminal=exact[-1])
    print(key,'late J',values['late']['coupled1']['J'],values['late']['skewer']['J'],
          'common change',values['late']['common_delta'],'single net',values['late']['net_single'],flush=True)
    return dict(denominator=den,support_sha256=digest.hexdigest(),hashes=fingerprints,frames=exact,**values)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group')
    args = ap.parse_args()
    root = check_group(args.group)
    summary = read(root/'summary.json')
    assert sha(root/'inputs.json')==summary['protocol_sha256']
    config = read(root/'inputs.json')
    verify_files(config)
    files = {name:sha(Path(__file__).with_name(name)) for name in
             ['carry_contrast.py','surface_trace.py','visible_flux.py','visible_contrast.py','skewer_contrast.py']}
    assert os.environ['NUMBA_CACHE_DIR']==str(T/'skewer_c') and cv2.getNumThreads()==1
    assert np.array_equal(st.FRAMES,np.arange(30,65))
    protocol = dict(frames=st.FRAMES,late=st.FRAMES[-10:],files=files,shifts=st.SHIFTS,
                    summary_sha256=sha(root/'summary.json'),cases=jobs(),only='paired native rendered controls')
    save(root/'contrast_protocol.json',protocol)
    rows = {}
    for job in jobs():
        key=job['key']
        entry=summary['results'][key]
        if entry['status']=='accepted':
            assert sha(root/key/'complete.json')==entry['complete_sha256']
            rows[key]=compare(job,root)
        else:
            assert entry['status']=='no_feasible_improvement' and not (root/key).exists()
            rows[key]=dict(status=entry['status'],measurement=None)
    verify_files(protocol)
    save(root/'contrast.json',dict(cases=rows,protocol_sha256=sha(root/'contrast_protocol.json')))


if __name__=='__main__':
    main()
