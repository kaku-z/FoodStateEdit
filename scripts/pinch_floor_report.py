"""Use identical replay metrics on every reference and new 65-frame control."""
from hashlib import sha256
from pinch_floor import np,OUT,read,save,sha,prepare,argparse,apply,centers,project
from pinch_floor_endpoints import acquired,Rotation
from pinch_floor_metrics import saved_states,reference_paths,metric
from foodstateedit.utensils.swept_pinch import axes


def replay(folder,group,d,x,keys):
    states = saved_states(folder,keys,group)
    vis = metric(d,states)
    gaps = np.array(vis['visible_contact']['clearance_px'])
    weak = gaps.min(1)
    assert weak.shape==(35,)
    positive = weak>0.
    sustained = np.minimum.accumulate(positive[::-1])[::-1]
    t = np.flatnonzero(sustained)
    rec = read(folder/'withdraw.json')
    info = read(folder/'complete.json')
    cert = read(folder/'com_margin.json')
    press = read(folder/'pressure.json')['stats']
    assert [row['frame'] for row in cert['frames']]==list(range(30,65))
    assert cert['radius_W']>0. and not cert['infeasible']
    assert cert['peak_required_normal_mg']<=5. and max(press['maximum_pressure_gap_W'],-press['min_gap_W'])<=.0005
    with np.load(folder/'control.npz') as a:
        y = np.bitwise_xor.accumulate(a['xor'],axis=0)
        labels = a['labels']
    assert y.shape==(65,480,640,3) and labels.shape==(65,480,640)
    assert y.dtype==labels.dtype==np.uint8
    assert np.array_equal(y[0],x['photo']) and np.array_equal(labels[0],x['target'])
    delta = np.abs(y[1:].astype(np.int16)-y[0]).mean()
    assert np.isfinite(delta) and delta==info['mean_delta_l1'] and delta>0.
    visible = np.flatnonzero((labels==2).any((1,2)))
    assert np.array_equal(visible,np.arange(visible[0],65))
    with np.load(folder/'motion.npz') as a:
        meshes = [dict(vertices=v,faces=a['tool_faces']) for v in a['tool_vertices']]
        camera = a['poses_camera']
        assert camera.shape==(65,4,4)
        active = np.flatnonzero(a['load_attached'])
        assert np.array_equal(active,np.arange(30,65))
    tips = np.stack([project(apply(p,axes(m,d.W)[:,0]*d.W),d.K)
                     for p,m in zip(camera,meshes,strict=True)])
    assert np.isfinite(tips).all() and tips.shape==(65,2,2)
    P0,M0,X0,A,B,head,g,mesh = acquired(d.cam,*states[0])
    P = camera[30:]
    R = P[:,:3,:3]
    X = P[:,:3,3]/d.W+R@A
    assert np.allclose(X[0],X0)
    wrist = X+R@g
    contact = project(centers(d,states[0])@R.transpose(0,2,1)+P[:,None,:3,3],d.K)
    assert contact.shape==(35,2,2)
    center = project(X,d.K)
    chord = contact[:,1]-contact[:,0]
    length = np.linalg.norm(chord,axis=1)
    assert length.min()>1.
    vec = center-contact.mean(1)
    # Both errors are relative to half the local projected span of the jaws.
    midpoint = np.linalg.norm(vec,axis=1)*2./length
    line = np.abs(vec[:,0]*chord[:,1]-vec[:,1]*chord[:,0])*2./length**2
    fraction = (vec*chord).sum(1)/length**2+.5
    lower = (chord[:,1]>0.)
    def peak(z):
        return float(np.max(np.linalg.norm(z,axis=-1)))
    def jerk(z):
        return np.mean((np.diff(z[:31],n=3,axis=0)*30.**3)**2,axis=0).sum()
    spin = Rotation.from_matrix(R@R[0].T).as_rotvec()
    omega = Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).as_rotvec()*24.
    J = jerk(wrist)+.5*jerk(X)+.06*jerk(spin)
    assert np.isfinite(J) and J>0.
    kinematics = dict(jerk_31_samples=float(J),jerk_61_samples=rec['jerk'],
        peak_rad_s=peak(omega),peak_rad_s2=peak(np.diff(omega,axis=0)*24.),
        peak_wrist_W_s=peak(np.diff(wrist,axis=0)*24.),
        peak_wrist_W_s2=peak(np.diff(wrist,axis=0,n=2)*24.**2),
        peak_screen_px_frame=peak(np.diff(center,axis=0)),
        peak_screen_px_frame2=peak(np.diff(center,n=2,axis=0)),
        peak_open_tip_px_frame=peak(np.diff(tips[:31],axis=0)),
        peak_open_tip_px_frame2=peak(np.diff(tips[:31],n=2,axis=0)),
        peak_carry_tip_px_frame=peak(np.diff(tips[30:],axis=0)),
        peak_carry_tip_px_frame2=peak(np.diff(tips[30:],n=2,axis=0)),
        turn_degrees=rec['rotation_deg'],centroid_px=center.tolist())
    placement = dict(second_is_lower_frames=int(lower.sum()),line_offset_halfspan=line.tolist(),
                     mid_offset_halfspan=midpoint.tolist(),centroid_fraction=fraction.tolist(),
                     midpoint_at_closure=float(midpoint[0]),line_at_closure=float(line[0]),
                     mean_midpoint=float(midpoint.mean()),mean_line=float(line.mean()))
    evidence = dict(first_sustained_bilateral=int(30+t[0]) if len(t) else None,
        min_f45_f64=float(weak[15:].min()),quarter_f45_f64=float(np.quantile(weak[15:],.25)),
        zero_weak_frames=(np.flatnonzero(~positive)+30).tolist(),
        side_floor=gaps.min(0).tolist(),f57_margin=gaps[27].tolist())
    print(folder.name,folder.parent.name,'delta_l1',delta,'attached',len(active),
        'bilateral',int(positive.sum()),'f45+',evidence['min_f45_f64'],
        'end photo',vis['terminal']['min_photo_area'],'J',J,'speed',peak(omega),
        'line f30',line[0],'mean line',line.mean(),'peak',cert['peak_required_normal_mg'])
    return dict(metrics=vis,placement=placement,extra=evidence,kinematics=kinematics,
        input_sha256=keys,photo_sha256=sha256(y[0].tobytes()).hexdigest(),
        target_sha256=sha256(x['target'].tobytes()).hexdigest(),
        control_sha256=sha(folder/'control.npz'),motion_sha256=sha(folder/'motion.npz'),
        first_tool_frame=int(visible[0]),delta_l1=float(delta),attached_frames=active.tolist(),
        pressure=press,peak_mg=cert['peak_required_normal_mg'],radius_W=cert['radius_W'],
        worst_frame=cert['worst_frame'],volume_error=info['relative_volume_error'],
        min_plate_clearance_W=info['binding']['min_plate_clearance_W'],
        min_obstacle_W=min(rec['neighbour_min']),exit_gap_px=rec['minimum_exit_gap_px'])


def run(a):
    folder,keys,x,d,_ = prepare(a.scene,a.tag,vars(a))
    assert a.motion.isidentifier()
    target = OUT/a.motion/folder.name
    old = reference_paths(a.reference,folder.name)
    baseline = read(OUT/'references'/folder.name/'baseline.json')
    scores = {}
    for name,prior in old.items():
        scores[name] = replay(prior,a.reference,d,x,keys)
        record = scores[name]
        assert dict(record['metrics'],motion_sha256=record['motion_sha256'],
                    control_sha256=record['control_sha256'])==baseline[name]
        save(folder/(name+'.json'),record)
    now = replay(target,'approach',d,x,keys)
    assert now['metrics']==read(target/'selected.json')['checks']['measure']
    changes = read(target/'changes.json')
    assert set(changes['comparisons'])==set(old)
    for name,compare in changes['comparisons'].items():
        assert compare['parent_sha256']==scores[name]['control_sha256']
        assert compare['frame0_equal'] and compare['target0_equal'] and compare['mean_delta_l1']>0.
    assert all(now[k]==changes[k] for k in ('control_sha256','photo_sha256','target_sha256'))
    scores[a.motion] = now
    save(folder/(a.motion+'.json'),now)
    save(folder/'summary.json',dict(scores=scores,changes=changes))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('motion')
    p.add_argument('--reference',choices=('approach','force'),required=True)
    run(p.parse_args())

