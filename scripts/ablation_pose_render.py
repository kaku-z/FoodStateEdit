"""Generate one registered cell of the development pose factorial, using native CPU optics."""
import argparse
from ablation_pose_setup import (ROOT, T, DEST, PARENT, ARMS, KEYS, check_files, protocol, save, sha, read,
                                 settings, encode, utc)
import json
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('protocol')
    ap.add_argument('arm',choices=ARMS)
    ap.add_argument('key',choices=KEYS)
    ap.add_argument('slot',type=int,choices=(0,1))
    args=ap.parse_args()
    settings(args.slot)

from ablation_pose_motion import (load_scene, assemble, validate_motion, resources, np, cv2, SHUTTER,
                                  EPS, fingerprint, raster_depth_normal, project, control)
from coupled_pickup import (calibrate, chromatic_scale, foreground, finish, complete_surfaces, frame,
                            complete_ambient)
from foodstateedit.utensils.natural_motion import apply


def label_plane(g,mesh,P,M):
    # Match the native renderer's 2x lattice and float32 depth ties. The
    # actual labels returned by frame() must agree pixel-for-pixel below.
    food=apply(M,g.food['vertices_source'])
    steel=apply(P,mesh['vertices'])
    screen=project(np.vstack((food,steel)),g.K)
    x,y=np.maximum(0,np.floor(screen.min(0)-4).astype(int))
    x1,y1=np.minimum([640,480],np.ceil(screen.max(0)+4).astype(int))
    w,h=x1-x,y1-y
    assert w>0 and h>0
    K=np.array([[2.,0.,-2*x],[0.,2.,-2*y],[0.,0.,1.]])@g.K
    zf=raster_depth_normal(food,g.food['faces'],K,2*w,2*h)[0]
    zt=raster_depth_normal(steel,mesh['faces'],K,2*w,2*h)[0]
    bg=cv2.resize(g.cam['bg_depth'][y:y1,x:x1],(2*w,2*h),interpolation=cv2.INTER_NEAREST)+.001*g.W
    seg=((zf<=bg)&(zf<=zt)).astype('uint8')+2*((zt<=bg)&(zt<zf)).astype('uint8')
    labels=np.zeros((480,640),np.uint8)
    labels[y:y1,x:x1]=cv2.resize(seg,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    return labels


def receiver(g):
    cam=g.cam
    plate=cv2.resize(g.x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    light=finish(cam,rgb=True)
    side=complete_surfaces(cam,g.s['state'])['side']
    old=cam['clean']
    new,stats,_=complete_ambient(cam,g.s['state'],plate)
    assert np.array_equal(old[~cam['target']],new[~cam['target']])
    serial=json.loads(json.dumps(stats,default=encode,allow_nan=False))
    assert serial==g.prior['receiver']
    return old,new,serial,light,side


def contrast(x,y):
    delta=abs(x.astype(np.int16)-y)
    active=delta.any(-1)
    return dict(mean_delta_l1=float(delta.mean()),max_delta=int(delta.max()),
        active_delta_l1=float(delta[active].mean()) if active.any() else None,
        changed=active.sum((1,2)),per_frame_l1=delta.mean((1,2,3)))


def render(g,trial,ori,dyn,admission_hash,started):
    assert not ori['failures']
    out=g.out
    cam=g.cam
    old,new,stats,light,side=receiver(g)
    mask=cam['target']
    assert mask.dtype==bool and mask.sum()>100 and np.array_equal(g.x['target'],mask)
    clip,labels=np.empty_like(g.old),np.empty_like(g.old_lab)
    clip[:29],labels[:29]=g.old[:29],g.old_lab[:29]
    nodes=[]
    for f in range(29,65):
        obj,p,a=trial.at(cam,f/2.)
        assert np.max(abs(p-trial.p[f]))<EPS and np.max(abs(a-trial.m[f]))<EPS
        seg=label_plane(g,obj,p,a)
        assert np.any(seg==1) and np.any(seg==2)
        opened=mask&(seg==0)
        cam['clean']=np.where(opened[...,None],new,old)
        def expose(camera,t):
            nodes.append(t)
            return trial.at(camera,t)
        clip[f],labels[f]=frame(cam,f/2.,SHUTTER,ss=2,pose_at=expose)
        assert np.array_equal(seg,labels[f]),(g.key,trial.arm,f,int((seg!=labels[f]).sum()))
        if f in (29,40,52,64):
            print(g.key,trial.arm,'rendered',f,'opened',int(opened.sum()),flush=True)
    assert np.array_equal(nodes,trial.clock['nodes'][:,1]) and len(nodes)==104
    assert light['finish']['samples']>0 and side['visible_samples']>side['nonzero']>0 and side['absolute_change']>0.
    assert np.array_equal(clip[0],g.x['photo']) and np.array_equal(labels[0]==1,mask)
    assert not labels[-1,mask].any()
    opening=mask&(labels==0)
    against=contrast(clip,g.old)
    assert 0<against['mean_delta_l1']<np.inf and against['active_delta_l1']>0.
    matched=contrast(clip,g.full)
    mismatch=(labels!=g.full_lab).sum((1,2))
    is_full=trial.arm=='a1t1'
    assert not mismatch[:29].any() and not matched['changed'][:29].any()
    print(g.key,trial.arm,'L1 vs carry',against['mean_delta_l1'],'L1 vs coupled1',matched['mean_delta_l1'],
          'label changes',int(mismatch.sum()),flush=True)
    audit=dict(vs_carry=against,vs_coupled1=matched,label_changes=mismatch,
        suffix_shutter_nodes=len(nodes),clean_sha256=fingerprint(old),completed_sha256=fingerprint(new),
        photo_sha256=fingerprint(clip[0]),prefix_sha256=fingerprint(clip[:29]),
        label_prefix_sha256=fingerprint(labels[:29]),rgb_sha256=fingerprint(clip),
        labels_sha256=fingerprint(labels),tool_vertices_sha256=fingerprint(trial.new['tool_vertices']),
        tool_faces_sha256=fingerprint(trial.new['tool_faces']),phase_sha256=trial.clock['phase_sha256'],
        node_sha256=trial.clock['node_sha256'],center_sha256=trial.clock['center_sha256'],
        node_center_sha256=trial.clock['node_center_sha256'],lighting_samples=light['finish']['samples'],
        side_samples=side)
    save(out/'render.json',audit)
    if is_full:
        assert np.array_equal(clip,g.full) and np.array_equal(labels,g.full_lab)
        assert not (clip!=g.old).any(-1)[~opening].any()
    else:
        assert 0.<matched['mean_delta_l1']<np.inf and mismatch[29:].sum()>0
    with (out/'control.npz').open('xb') as f:
        np.savez_compressed(f,xor=np.vstack([clip[:1],clip[1:]^clip[:-1]]),labels=labels)
    raw,mask_check=control(out,g.x['photo'])
    assert np.array_equal(clip,raw) and np.array_equal(labels,mask_check)
    check_files(g.row['files'])
    record=dict(request=g.request,tool=g.kind,parent=g.job,control_sha256=sha(out/'control.npz'),
        prior_sha256=sha(g.carry/'control.npz'),relative_volume_error=ori['relative_volume_error'],
        binding=ori['binding'],orientation=sha(out/'orientation.json'),pose_sha256=ori['new_sha256'],
        rotation_eta=g.row['rotation_eta'] if trial.a else 0.,time_eta=trial.clock['eta'],
        maxima=dyn['maxima'],mean_delta_l1=against['mean_delta_l1'],active_delta_l1=against['active_delta_l1'],
        receiver=stats,original_pixels=mask.sum(),exposed=opening.sum((1,2)),changed=against['changed'],
        arm=trial.arm,key=g.key,angle_factor=trial.a,time_factor=trial.t,theta_rad=trial.theta,
        transport=[trial.clock['start'],trial.clock['finish']],coupled1_sha256=g.prior['control_sha256'],
        vs_coupled1_l1=matched['mean_delta_l1'],protocol_sha256=admission_hash,
        audit={name:sha(out/name) for name in ('render.json','clock.json','geometry.json','support.json','dynamics.json')},
        resources=resources(),started_utc=started,finished_utc=utc())
    save(out/'complete.json',record)
    print('ok',trial.arm,g.key,record['control_sha256'],flush=True)


def run(args):
    start=utc()
    print(start,args.arm,args.key,resources(),flush=True)
    plan=protocol(args.protocol)
    row,=[x for x in plan['cases'] if x['key']==args.key]
    out=DEST/args.arm/args.key
    assert not out.exists()
    g=load_scene(row,out)
    trial=assemble(g,args.arm)
    ori,dyn=validate_motion(g,trial)
    if ori['failures']:
        save(out/'rejected.json',dict(arm=args.arm,key=args.key,failures=ori['failures'],
            protocol_sha256=args.protocol,orientation_sha256=sha(out/'orientation.json')))
        raise SystemExit(3)
    render(g,trial,ori,dyn,args.protocol,start)


if __name__=='__main__':
    run(args)
