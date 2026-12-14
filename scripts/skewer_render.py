"""Render accepted development grasps on the coupled1 camera, shutter and ambient receiver."""
import argparse
import json
from skewer_core import (T, Path, np, cv2, read, save, sha, scene, load, jobs, travel, triangle_volume)
from skewer_verify import assembly
from skewer_solve import check_group, verify_files
from skewer_guard import carry_gate
from coupled_pickup import (calibrate, chromatic_scale, foreground, finish, complete_surfaces,
                            complete_ambient, frame, Image)
from foodstateedit.video.contour_render import raster_depth_normal
from skewer_core import apply,project


def write_motion(out,g,r,C,before,after,verification):
    P = np.empty_like(g.P)
    P[:28] = np.stack([before(t/2.)[1] for t in range(28)])
    P[28:] = g.M[28:]@C
    assert abs(np.linalg.det(P[:,:3,:3])-1.).max()<1.e-10
    for i in range(65):
        _,p,m = (before if i<=28 else after)(i/2.)
        assert np.max(abs(p-P[i]))<1.e-8 and np.max(abs(m-g.M[i]))<1.e-8
    link = np.linalg.solve(P[28:],g.M[28:])
    rigid = float(abs(link-link[0]).max())
    drift = float(abs(g.m['tool_vertices']-g.tool['vertices']).max())
    floor = float(((travel(g.M,g.V)-g.o)@g.n).min()/g.W)
    clearance = float(((travel(P,g.tool['vertices'])-g.o)@g.n).min()/g.W)
    volume = triangle_volume(g.V,g.F)
    assert volume>0
    err = max(abs(triangle_volume(v,g.F)/volume-1.) for v in travel(g.M,g.V))
    dc = travel(g.M,g.center[None,:])[:,0]
    rise = float((dc[-1]-dc[28])@g.n/g.W)
    assert rise>.14 and floor>-1.e-7 and clearance>0 and rigid<1.e-8 and drift<1.e-8*g.W
    assert err<1.e-8 and np.isfinite(P).all() and np.linalg.norm(P-g.P)>0.
    binding = dict(bind_frame=28,rigid_error=rigid,tool_drift=drift,min_plate_clearance_W=clearance,
                   min_food_clearance_W=floor)
    with (out/'motion.npz').open('xb') as f:
        np.savez_compressed(f,**dict(g.m,poses_camera=P))
    chk = load(out/'motion.npz')
    assert set(chk)==set(g.m) and np.array_equal(chk['poses_camera'],P)
    for k,v in g.m.items():
        assert chk[k].dtype==v.dtype
        if k!='poses_camera':
            assert np.array_equal(chk[k],v),k
    orientation = dict(old_sha256=g.meta['pose_sha256'],new_sha256=sha(out/'motion.npz'),
        theta=g.theta,clock=sha(T/'beat3/clock.json'),relative_volume_error=err,binding=binding,
        rise_W=rise,pose_delta_l1=abs(P-g.P).mean(),unchanged=[k for k in chk if k!='poses_camera'],
        choice=r['choice'],route=r['route'],support=r['support'],clock_check=r['clock'],
        assessment=verification)
    save(out/'orientation.json',orientation)
    return orientation


def calibrate_receiver(g):
    cam = g.cam
    plate = cv2.resize(g.scene['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    light = finish(cam,rgb=True)
    side = complete_surfaces(cam,g.state['state'])['side']
    old = cam['clean']
    new,stats,_ = complete_ambient(cam,g.state['state'],plate)
    assert np.array_equal(old[~cam['target']],new[~cam['target']])
    assert json.loads(json.dumps(stats,default=lambda x:x.tolist()))==g.meta['receiver']
    return old,new,stats,side,light


def mask_at(g,mesh,P,M):
    # Native 2x raster lattice, no radiance or shading. Verify the result
    # against the actual label plane on every rendered frame.
    V = apply(M,g.V)
    U = apply(P,mesh['vertices'])
    q = project(np.vstack([V,U]),g.K)
    x,y = np.maximum(0,np.floor(q.min(0)-4).astype(int))
    a,b = np.minimum([640,480],np.ceil(q.max(0)+4).astype(int))
    w,h = a-x,b-y
    K = np.array([[2.,0.,-2*x],[0.,2.,-2*y],[0.,0.,1.]])@g.K
    f = raster_depth_normal(V,g.F,K,2*w,2*h)[0]
    u = raster_depth_normal(U,mesh['faces'],K,2*w,2*h)[0]
    z = cv2.resize(g.cam['bg_depth'][y:b,x:a],(2*w,2*h),interpolation=cv2.INTER_NEAREST)+.001*g.W
    fg = ((f<=z)&(f<=u)).astype(np.uint8)+2*((u<=z)&(u<f)).astype(np.uint8)
    seg = np.zeros((480,640),np.uint8)
    seg[y:b,x:a] = cv2.resize(fg,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    return seg


def expose(g,i,poses,old,new):
    cam = g.cam
    pre,post = poses
    def take(camera,t):
        assert camera is cam
        return (pre if i<=28 else post)(t)
    if i<=28:
        cam['clean']=old
    else:
        obj,p,a = take(cam,i/2.)
        seg = mask_at(g,obj,p,a)
        cam['clean'] = np.where((cam['target']&(seg==0))[...,None],new,old)
    rgb,lab = frame(cam,i/2.,.12,pose_at=take)
    if i>=29:
        assert np.array_equal(lab,seg) and (lab==1).any() and (lab==2).any()
    return rgb,lab


def reproduction(g,old,new,rgb,labels):
    poses = assembly(g,g.C,0.)
    err = []
    for i in (12,21,25,28,38,59):
        raw,lab = expose(g,i,poses,old,new)
        diff = abs(raw.astype('int16')-rgb[i])
        err.append(dict(frame=i,max=diff.max(),mean=diff.mean(),labels=int((lab!=labels[i]).sum())))
    print(g.key,'source reproduction',err,flush=True)
    assert all(q['max']<=1 and q['mean']<.0002 and q['labels']==0 for q in err),err
    return err

def render(g,solution,out,digest):
    r = solution['selected']
    C = np.asarray(r['choice']['contact'])
    gate = carry_gate(g,C)
    assert not gate['failed'],gate
    assert r['support']['status']=='feasible' and r['contact']['embedded']>=2
    assert len(r['support']['frames'])==37 and r['view']['late_min']>=2
    poses = assembly(g,C,r['route']['approach_height_W'])
    trace = write_motion(out,g,r,C,*poses,verification=gate)
    old,new,stats,side,light = calibrate_receiver(g)
    control = load(g.folder/'control.npz')
    rgb = np.bitwise_xor.accumulate(control['xor'],axis=0)
    lab = control['labels']
    mask = g.cam['target']
    assert rgb.shape==(65,480,640,3) and lab.shape==(65,480,640)
    assert lab.dtype==rgb.dtype==np.uint8 and np.array_equal(rgb[0],g.scene['photo'])
    assert np.array_equal(lab[0],mask.astype(np.uint8))
    reproduction_check = reproduction(g,old,new,rgb,lab)
    clip,labels = np.empty_like(rgb),np.empty_like(lab)
    clip[0],labels[0] = rgb[0],lab[0]
    counts = light['finish']['samples']
    for i in range(1,65):
        clip[i],labels[i] = expose(g,i,poses,old,new)
        if i%16==0:
            print(g.key,'rendered frame',i,flush=True)
    measured = light['finish']['samples']-counts
    assert measured>0 and side['visible_samples']>side['nonzero']>0 and side['absolute_change']>0
    assert all((labels[18:]==k).any((1,2)).all() for k in (1,2))
    assert labels.max()==2 and not labels[-1,mask].any()
    delta = abs(clip.astype(np.int16)-rgb)
    changed = delta.any(-1)
    assert changed[64].any() and changed[28].any() and not changed[0].any()
    assert (labels[28:]!=lab[28:]).any() and delta.mean()>0.
    with (out/'control.npz').open('xb') as f:
        np.savez_compressed(f,xor=np.vstack([clip[:1],clip[1:]^clip[:-1]]),labels=labels)
    check = load(out/'control.npz')
    assert np.array_equal(check['labels'],labels)
    assert np.array_equal(np.bitwise_xor.accumulate(check['xor'],axis=0),clip)
    indices = [18,28,55,64]
    Image.fromarray(np.vstack([np.hstack(list(x[indices])) for x in (rgb,clip)])).save(out/'control.jpg',quality=97)
    clipped = mask&(labels==0)
    record = dict(request=g.keys,tool='fork',parent=g.job,control_sha256=sha(out/'control.npz'),
        prior_sha256=g.meta['control_sha256'],relative_volume_error=trace['relative_volume_error'],
        binding=trace['binding'],orientation=sha(out/'orientation.json'),pose_sha256=trace['new_sha256'],
        rotation_eta=g.meta['rotation_eta'],time_eta=g.meta['time_eta'],maxima=r['clock']['maxima'],
        mean_delta_l1=delta.mean(),active_delta_l1=delta[changed].mean(),receiver=stats,
        original_pixels=int(mask.sum()),exposed=clipped.sum((1,2)),changed=changed.sum((1,2)),
        solution_sha256=digest,reproduction=reproduction_check,steel_samples=measured,
        prior_folder=str(g.folder),camera='native_pickup',half_exposure_frames12=.12,
        visibility=dict(old=solution['baseline']['exposure']['late'],new=r['exposure']['late']),
        peak_required_normal_mg=r['support']['peak_mg'])
    save(out/'complete.json',record)
    print(g.key,'accepted, control',record['control_sha256'],'motion',record['pose_sha256'],flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checks')
    ap.add_argument('out')
    args = ap.parse_args()
    source,root = check_group(args.checks),check_group(args.out)
    result = read(source/'solutions.json')
    assert sha(source/'protocol.json')==result['protocol_sha256']
    source_protocol = read(source/'protocol.json')
    verify_files(source_protocol)
    cases = jobs()
    own = [Path(__file__),Path(__file__).with_name('skewer_guard.py'),
           Path(__file__).with_name('coupled_pickup.py'),Path(__file__).with_name('receiver_ambient.py')]
    files = {p.name:sha(p) for p in own}
    reference = read(T/'coupled1/inputs.json')
    assert files['coupled_pickup.py']==reference['code'] and files['receiver_ambient.py']==reference['ambient']
    root.mkdir()
    inputs = dict(cases=cases,files=files,checks=args.checks,checks_sha256=sha(source/'solutions.json'))
    save(root/'inputs.json',inputs)
    results = {}
    for job in cases:
        key=job['key']
        path=source/key/'solution.json'
        digest=sha(path)
        assert result['solutions'][key]==digest
        solution=read(path)
        assert solution['key']==key
        if solution['status']=='no_feasible_improvement':
            assert solution['selected'] is None
            results[key]=dict(status=solution['status'],solution_sha256=digest)
            continue
        assert solution['status']=='accepted'
        out=root/key
        g=scene(job,out)
        render(g,solution,out,digest)
        results[key]=dict(status='accepted',solution_sha256=digest,complete_sha256=sha(out/'complete.json'))
    verify_files(inputs)
    verify_files(source_protocol)
    save(root/'summary.json',dict(results=results,protocol_sha256=sha(root/'inputs.json')))


if __name__=='__main__':
    main()
