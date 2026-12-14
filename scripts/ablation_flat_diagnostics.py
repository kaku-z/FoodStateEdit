"""Geometric diagnostics only. No adjustment to either control or to the contrast support."""
from itertools import combinations
import csv
from ablation_flat_contrast import OUT,BASE,sys,Path,np,st,read,load,save,sha,score_pair,aggregate


def nearest_simplex(vertices):
    # Any point of a 3D convex hull has a convex representation with <=4 atoms.
    # Search the faces of the small active simplex, retaining feasible projections.
    assert 2<=len(vertices)<=5 and vertices.shape[1]==3
    best = np.inf
    for n in range(1,min(4,len(vertices))+1):
        for ids in combinations(range(len(vertices)),n):
            a = vertices[list(ids)]
            t = np.linalg.lstsq((a[1:]-a[0]).T,-a[0],rcond=None)[0]
            w = np.r_[1.-t.sum(),t]
            if w.min()>=-1.e-12:
                w = np.maximum(w,0)
                p = (w/w.sum())@a
                if p@p<best:
                    best = p@p
                    subset,point = a,p
    assert np.isfinite(best)
    return subset,point


def hull_gap(a,b):
    # Units of support width W in the shared tool frame. A strict positive
    # separating-axis certificate applies to the actual (possibly nonconvex) sets.
    p = a[0]-b[0]
    subset = p[None]
    lower = 0.
    witness = None
    for iterations in range(1,129):
        upper = np.linalg.norm(p)
        if upper-lower<=1.e-8:
            break
        n = p/upper
        y = a[np.argmin(a@n)]-b[np.argmax(b@n)]
        if n@y>lower:
            lower,witness = float(n@y),n.copy()
        if upper-lower<=1.e-8:
            break
        subset,p = nearest_simplex(np.vstack([subset,y]))
    upper = np.linalg.norm(p)
    assert -1.e-11<=upper-lower<=1.e-8,(lower,upper)
    if witness is not None:
        assert abs(np.linalg.norm(witness)-1)<1.e-10
        assert abs(np.min(a@witness)-np.max(b@witness)-lower)<1.e-10
        witness = witness.tolist()
    return dict(lower_W=lower,upper_W=float(upper),axis=witness,iterations=iterations)


def separation(folder,rec):
    motion = load(folder/'motion.npz')
    source = Path(rec['parent']['src'])
    W = float(load(source/'scene.npz')['W'])
    full = load(source/'surface.npz')['vertices_source']
    flat = load(folder/'plane.npz')['vertices_source']
    link = np.linalg.solve(motion['poses_camera'][28:],motion['material_poses_camera'][28:])
    V = motion['tool_vertices'][28:]/W
    assert np.max(abs(link-link[0]))<1.e-8 and np.max(abs(V-V[0]))<1.e-8
    parts = [V[0]]
    if rec['tool']=='chopsticks':
        parts = np.split(V[0],2)
        assert parts[0][:,1].mean()<0<parts[1][:,1].mean()
    return {k:[hull_gap(st.apply(link[0],v)/W,jaw) for jaw in parts]
            for k,v in (('full',full),('flat',flat))}


def diagnose(folder,rec):
    assert sha(folder/'motion.npz')==rec['pose_sha256'] and sha(folder/'plane.npz')==rec['plane_sha256']
    rows = read(folder/'comparison.json')
    geom = read(folder/'geometry.json')
    assert [r['frame'] for r in rows]==list(range(29,65))
    assert rec['planned_layers']==rec['executed_layers']==104
    assert rec['planned_frames']==rec['executed_frames']==list(range(29,65))
    assert all(np.isfinite(r['delta_l1']) and r['delta_l1']>0 for r in rows)
    area = [r['area_ratio'] for r in rows]
    missing = {}
    for arm in ('solid','flat'):
        missing[arm] = [[r['frame'] for r in rows if r[arm]['touch'][index]==0]
                        for index in range(len(rows[0][arm]['touch']))]
    gaps = separation(folder,rec)
    detail = dict(touch_absent=missing,convex_gap=gaps)
    summary = dict(key=folder.name,delta_l1=rec['mean_delta_l1'],changed_l1=rec['active_delta_l1'],
        min_delta_l1=min(r['delta_l1'] for r in rows),tool_xor_29=rows[0]['xor_tool'],
        step_29_full=rows[0]['step_solid_l1'],step_29_flat=rows[0]['step_flat_l1'],
        anchor_drift_px=max(geom['center_drift_px']),min_clearance_W=geom['min_clearance_W'],
        min_facing_cos=geom['min_facing_cos'],min_area_ratio=min(area),last_area_ratio=area[-1],
        last_surface_rms_px=geom['reprojection_rms_px'][-1],
        mean_visible_center_shift_px=float(np.mean([r['visible_center_shift'] for r in rows])),
        mean_exposure_xor_px=float(np.mean([r['xor_exposed'] for r in rows])),
        max_exposure_xor_px=max(r['xor_exposed'] for r in rows),
        no_touch_frames_full=len(set().union(*missing['solid'])),
        no_touch_frames_flat=len(set().union(*missing['flat'])),
        max_separation_lower_W_full=max(j['lower_W'] for j in gaps['full']),
        max_separation_lower_W_flat=max(j['lower_W'] for j in gaps['flat']))
    return detail,summary


def run(controls,tracks,dest):
    dest.mkdir()
    measurements = read(tracks/'control.json')
    rows,detail,aggs = [],{},{}
    for k,r in measurements['cases'].items():
        folder = controls/k
        rec = read(folder/'complete.json')
        assert r['hashes']['flat']==rec['control_sha256']==sha(folder/'control.npz')
        assert r['hashes']['full']==sha(BASE/k/'control.npz')
        detail[k],row = diagnose(folder,rec)
        rows.append(row)
        print(k,'step full / flat',round(row['step_29_full'],4),round(row['step_29_flat'],4),
              'no touch',row['no_touch_frames_full'],row['no_touch_frames_flat'],
              'flat gap',round(row['max_separation_lower_W_flat'],7),flush=True)
        # Exercise the same direct-from-disk API that will later take model RGB.
        clips = [np.bitwise_xor.accumulate(load(p/'control.npz')['xor'],axis=0) for p in (folder,BASE/k)]
        aggs[k],repeated = score_pair(k,*clips,root=tracks)
        assert all(v==r[name] for name,v in repeated.items())
    totals = aggregate(aggs,tracks)
    assert len(rows)==10 and all(v==measurements[name] for name,v in totals.items())
    with (dest/'geometry.csv').open('x',encoding='utf8',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(dest/'checks.json',dict(script_sha256=sha(Path(__file__)),cases=detail,table=rows,
        measurement_sha256=sha(tracks/'control.json'),controls_sha256=sha(controls/'outcomes.json'),
        exact_score_pair_replays=len(aggs),totals_reproduced=True))
    print('verified all score_pair results and totals',flush=True)


if __name__=='__main__':
    assert len(sys.argv)==4 and all(arg.isidentifier() for arg in sys.argv[1:])
    run(*(OUT/name for name in sys.argv[1:]))

