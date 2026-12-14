"""Re-render all 65 frames with identical pre-binding geometry and a corrected wrist."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,load,read,sha,DT,apply,project,
                           emit,validate,chromatic_scale,exposures)
from entry_curve import planned
from entry_emit import check_load,checked_visibility,handle
from entry_lift import ClearLift
from entry_ray import LIMIT,T35,T61,inspect,solid_center,Rotation,lift_basis,smooth,MARGIN
from entry_verify import verify
from scipy.optimize import least_squares


def recover(src,base,out):
    old = read(base/'complete.json')
    rec = read(base/'withdraw.json')
    prior = read(base/'verified.json')
    assert rec==old['lift'] and old['control_sha256']==sha(base/'control.npz')
    assert prior['motion_sha256']==sha(base/'motion.npz')
    assert prior['complete_sha256']==sha(base/'complete.json')
    keys,x,s,cam,origin,nominal,field = planned(src,out)
    assert old['request']==keys and old['tool']=='fork'
    assert read(base/'request.json')==read(out/'request.json')
    for key in ('initial.json','engage.json','penetration.json','penetration_yield.json'):
        assert read(out/key)==read(base/key)
    assert read(base/'selected_arc.json')['default']==nominal
    unturned,details = ClearLift(cam,origin,nominal).trial(rec['waypoint_height'],rec['delay_fraction'],rec['camera_fraction'])
    assert all(rec['arc_cost' if k=='cost' else k]==v for k,v in details.items())
    repeated,_ = validate([unturned(i/2.) for i in range(65)],cam)
    m = load(base/'motion.npz')
    assert set(repeated)==set(m) and all(np.array_equal(repeated[k],m[k]) for k in m)
    print('all original 65 poses, meshes, binding flags exactly reproduced',flush=True)
    return keys,x,s,cam,unturned,field,m,rec


def changed(cam,unturned,path,theta):
    tool = cam['mesh']
    def motion(t):
        if t<=15.+DT:
            return unturned(t)
        P,M,C = path(min(1.,(t-15.)/15.),theta)
        return tool,P[0],M[0]
    return motion


def wrist_record(cam,path,theta,result,rec):
    # Recover the orientation parameters in the same world-up and local YX
    # convention as joint_camera.destination. Keep the nominal parameters too.
    n,W = cam['axes'][:,2],cam['W']
    P,M,C = path(T61,theta)
    R0,goal = P[0,:3,:3],P[-1,:3,:3]
    spin = Rotation.from_matrix(P[:,:3,:3]@R0.T).as_rotvec()
    def residual(angles):
        yaw,pitch,roll = angles
        R = Rotation.from_rotvec(np.deg2rad(yaw)*n).as_matrix()@R0@Rotation.from_euler('YX',[pitch,roll],degrees=True).as_matrix()
        return Rotation.from_matrix(goal@R.T).as_rotvec()
    start = [rec['heading_deg'],rec['pitch_change_deg'],rec['roll_deg']]
    sol = least_squares(residual,start,gtol=1.e-14,ftol=1.e-14,xtol=1.e-14)
    assert sol.success and np.max(abs(residual(sol.x)))<1.e-10
    yaw,pitch,roll = sol.x.tolist()
    assert -40.<=yaw<=40. and -39.<=pitch<=-1. and abs(roll)<=30.,sol.x
    wrist = P[:,:3,:3]@np.array([-.45,0.,.03])+P[:,:3,3]/W
    def jerk(v):
        return np.mean(np.sum((np.diff(v,3,axis=0)*60**3)**2,axis=1))
    effort = jerk(wrist)+.5*jerk(C/W)+.06*jerk(spin)
    assert np.max(abs(project(C[-1],cam['K'])-rec['goal']))<1.e-9
    assert abs((C[-1]-C[0])@n/W-rec['height'])<1.e-9
    return dict(rec,heading_deg=yaw,pitch_change_deg=pitch,roll_deg=roll,visibility=result['visibility'],
          margin_px=result['end_margin_px'],minimum_margin_px=result['margin_px'],jerk=float(effort),
          withdrawal=result['withdrawal'],rotation_deg=float(np.rad2deg(np.linalg.norm(spin[-1]))),
          ray_correction_rad=theta.tolist(),ray_correction_deg=result['angle_deg'],
          correction_onset12=float(15.+DT),correction_join12=15.5,
          nominal_joint_arc=rec,score_scope='cost and arc_cost are original selection scores before ray correction')


def validate_change(cam,old,new,prior,motion,result,times):
    for k in old:
        if k in ('poses_camera','material_poses_camera'):
            assert np.array_equal(old[k][:31],new[k][:31])
            assert np.max(abs(old[k][31:]-new[k][31:]))>0.
        else:
            assert np.array_equal(old[k],new[k])
    C = solid_center(cam['food'])
    changed = []
    for t in times:
        _,p,m = prior(t)
        _,q,b = motion(t)
        drift = np.linalg.norm(apply(b,C)-apply(m,C))/cam['W']
        rotation = np.rad2deg(Rotation.from_matrix(q[:3,:3]@p[:3,:3].T).magnitude())
        if t<=15.+DT:
            assert np.array_equal(p,q) and np.array_equal(m,b)
        if t>=15.:
            assert np.max(abs(np.linalg.solve(q,b)-np.linalg.solve(p,m)))<1.e-10
        changed.append([drift,rotation])
    dc,angle = np.max(changed,axis=0)
    assert dc<1.e-10 and angle<=LIMIT+1.e-9 and abs(angle-result['angle_deg'])<1.e-8
    return dict(max_center_error_W=float(dc),peak_rotation_correction_deg=float(angle),
                pose_delta_l1=float(np.abs(new['poses_camera'][30:]-old['poses_camera'][30:]).mean()),
                unchanged_prefix_frames=31,trajectory_samples=len(times))


def decoded(base,out):
    a,b = [load(p/'control.npz') for p in (base,out)]
    assert all(np.array_equal(a[k][:31],b[k][:31]) for k in ('labels','xor'))
    old,new = [np.bitwise_xor.accumulate(z['xor'],axis=0) for z in (a,b)]
    assert np.array_equal(old[:31],new[:31])
    difference = np.abs(new.astype('int16')-old)
    changed = (difference>0).any(-1)
    assert not changed[:31].any() and changed[31:].any()
    material = [(z['labels']==1).sum((1,2)).tolist() for z in (a,b)]
    widths = []
    from entry_ray import width
    for i in range(30,65):
        widths.append(dict(frame=i,before=width(a['labels'][i]==1),after=width(b['labels'][i]==1)))
    return dict(prior_sha256=sha(base/'control.npz'),control_sha256=sha(out/'control.npz'),
                unchanged_rgb_labels_prefix=31,first_changed_frame=int(np.flatnonzero(changed.any((1,2)))[0]),
                changed_pixels=int(changed.sum()),active=changed.sum((1,2)).tolist(),
                control_pair_mean_delta_l1=float(difference.mean()),active_delta_l1=float(difference[changed].mean()),
                label_shapes=widths)


def solve(src,base,out):
    keys,x,s,cam,prior,field,old,rec = recover(src,base,out)
    path,result = inspect(cam,cam['mesh'],old,rec,out)
    theta = np.array(result['theta'])
    motion = changed(cam,prior,path,theta)
    lift = wrist_record(cam,path,theta,result,rec)
    save(out/'withdraw.json',lift)
    times = np.unique(np.r_[np.arange(32*24+1)/24.,[t for _,_,t in exposures()]])
    handle(cam,motion,times,out)
    new,check = validate([motion(i/2.) for i in range(65)],cam)
    deltas = validate_change(cam,old,new,prior,motion,result,times)
    save(out/'trajectory_check.json',deltas)
    print('fixed centres, rigid check',deltas,flush=True)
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
    done = read(out/'complete.json')
    assert done['binding']==check and done['request']==keys and done['tool']=='fork'
    assert done['relative_volume_error']<1.e-8 and done['mean_delta_l1']>0.
    emitted = load(out/'motion.npz')
    assert set(new)==set(emitted) and all(np.array_equal(new[k],emitted[k]) for k in new)
    pair = decoded(base,out)
    save(out/'comparison.json',pair)
    save(out/'orientation.json',dict(result,**deltas,old_sha256=sha(base/'motion.npz'),
        new_sha256=sha(out/'motion.npz'),prior_control_sha256=sha(base/'control.npz'),
        binding=check,relative_volume_error=done['relative_volume_error']))
    print('verified identical RGB and labels 0..30, first changed',pair['first_changed_frame'],
          'pair delta',pair['control_pair_mean_delta_l1'],'control',pair['control_sha256'],flush=True)


if __name__=='__main__':
    assert len(sys.argv)==4 and all(t.isalnum() for t in sys.argv[1:])
    key = sys.argv[3]+'_fork'
    solve(SRC/sys.argv[3],OUT/sys.argv[1]/key,OUT/sys.argv[2]/key)
