"""Emit a separate fork control from geometry. Keep the original renderer untouched."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,read,apply,project,withdraw,emit,
                           audit_camera,exposures,validate,image_sample,chromatic_scale)
from entry_choices import MARGIN
from entry_curve import planned
from entry_lift import trialset,ClearLift
from entry_volume import bounds
from entry_verify import verify


def choose_lift(cam,field,original,record,out):
    # Compute the candidate metrics inside this request. No stored trajectories,
    # selected indices, scene names, or previous controls enter the planner.
    trialset(cam,field,original,record,out)
    rows = read(out/'search.json')['attempts']
    valid = [r for r in rows if r['veto'] is None]
    assert valid
    best = min(valid,key=lambda r:(-r['points'][0],r['peak_inside'],r['total_inside'],r['cost']))
    chosen,meta = ClearLift(cam,original,record).trial(best['waypoint_height'],best['delay_fraction'],best['camera_fraction'])
    assert all(meta[k]==best[k] for k in meta)
    assert meta['minimum_step_px']>=-.02 and meta['minimum_plate_W']>=-1.e-7 and meta['minimum_margin_px']>=17.
    # Keep the destination cost distinct from the arc cost.
    lift = dict(record,**{k:v for k,v in meta.items() if k!='cost'},arc_cost=meta['cost'])
    save(out/'selected_arc.json',dict(default=record,screened=len(rows),eligible=len(valid),chosen=best))
    print('selected lift',lift,flush=True)
    return chosen,lift


def checked_visibility(cam,motion,out):
    bad = audit_camera(cam,motion,out/'camera.json')
    assert not bad
    records = sorted(read(out/'camera.json')['rows'],key=lambda r:r['t12'])
    on = [r for r in records if r['projected']>0]
    assert on and all(r['visible']>0 for r in on)
    assert all(r['visible']>0 for r in records if r['t12']>=on[0]['t12'])
    row = on[0]
    sample = motion(row['t12'])
    fine = {str(ss):image_sample(cam,sample,ss) for ss in (1,2,4,8)}
    save(out/'edge.json',dict(first=row,scale=fine))
    assert all(r['projected']==r['visible']>0 for r in fine.values())
    blocked = sum(r['blocked_by_scene']>0 for r in records)
    print('first crossing exposure',row,'scene-hidden exposure count',blocked,flush=True)
    assert blocked==0


def check_load(cam,field,motion,times,out):
    """Report all cloud points bracketed by the food's upper/lower shells.
    This is deliberately independent of the fork clearance and optical tests.
    """
    x,q = field.clouds['depth']
    xy = project(q@field.U.T*field.W+field.O,cam['K'])
    indices = np.floor(xy).astype(int)
    assert indices.min()>=0 and np.all(indices<[640,480])
    origin = cv2.distanceTransform((~cam['target']).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    offset = origin[indices[:,1],indices[:,0]]
    rows,all_points = [],set()
    for t in times:
        _,_,M = motion(t)
        l,h = bounds(field,M)
        support = np.isfinite(l)
        assert np.array_equal(support,np.isfinite(h))
        signed = np.maximum(l,-h)
        hit = np.flatnonzero(signed<0.)
        all_points.update(hit.tolist())
        row = dict(t12=float(t),columns=int(support.sum()),fully_above=int(np.sum(h[support]<0)),
                   lower_gap_W=float(l.min()) if support.any() else None,
                   surface_gap_W=float(signed.min()) if support.any() else None,bracketed=len(hit),
                   points=hit.tolist(),max_distance_from_source_px=float(offset[hit].max(initial=0.)))
        rows.append(row)
    witnesses = [dict(column=k,xy=xy[k].tolist(),source_distance_px=float(offset[k])) for k in sorted(all_points)]
    groups = {}
    for name,first,last in [('static',0.,9.),('insertion',9.,15.),('bound',15.,32.)]:
        group = [r for r in rows if first<=r['t12']<=last]
        flagged = [r for r in group if r['bracketed']>0]
        groups[name] = dict(samples=len(group),flagged=len(flagged),
             latest_flagged_t12=max((r['t12'] for r in flagged),default=None),
             max_distance_from_source_px=max(r['max_distance_from_source_px'] for r in group),
             min_lower_gap_W=min(r['lower_gap_W'] for r in group if r['columns']),
             min_surface_gap_W=min(r['surface_gap_W'] for r in group if r['columns']),
             peak_bracketed=max(r['bracketed'] for r in group))
    save(out/'load_observations.json',dict(groups=groups,witnesses=witnesses,rows=rows))
    print('payload residuals',groups,flush=True)


def handle(cam,motion,times,out):
    rows = []
    for t in times:
        mesh,P,_ = motion(t)
        heel = mesh['vertices'][:,0]<=-.749*cam['W']
        uv = project(apply(P,mesh['vertices']),cam['K'])
        rows.append(dict(t12=float(t),leftmost_heel_x=float(uv[heel,0].min()),rightmost_x=float(uv[:,0].max())))
    low = min(rows,key=lambda r:r['leftmost_heel_x'])
    save(out/'handle.json',dict(minimum=low,rows=rows))
    print('minimum heel x',low,flush=True)
    return low['leftmost_heel_x']


def solve(src,out,*,outside=False):
    keys,x,s,cam,initial,record,field = planned(src,out,outside=outside)
    motion,lift = choose_lift(cam,field,initial,record,out)
    save(out/'withdraw.json',lift)
    times = np.unique(np.r_[np.arange(32*24+1)/24.,[t for _,_,t in exposures()]])
    heel = handle(cam,motion,times,out)
    if outside:
        assert heel>644.
    rows = field.sweep(motion,times,out/'all_steel.json')
    for bank in rows:
        assert all(r['plate_W']>0. and (r['gap_W'] is None or r['gap_W']>MARGIN) for r in rows[bank])
    check_load(cam,field,motion,times,out)
    checked_visibility(cam,motion,out)
    def sample(camera,t):
        assert camera is cam
        return motion(t)
    emit(cam,keys,x,out,sample,lift,profile=chromatic_scale,unseen=s['state'])
    verify(src,out)


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isalnum() for arg in sys.argv[1:])
    solve(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'))
