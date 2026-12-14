"""Carry the same selected solid under three different modes of support."""
from prepare_projected_pickup import KEYS,OUT,save,read,sha,load,np,sys,apply,project,Image,cv2,axial_depth
from prepare_native_scene import native_scene,camera_model,frame
from prepare_native_pickup import init,store_native
from prepare_pickup_tracks import correspondence
from foodstateedit.video.native_pickup import state_at
from foodstateedit.video.pickup_environment import calibrate
from foodstateedit.video.photo_transport import foreground,source_light
from foodstateedit.utensils.formed_steel import forged_fork
from foodstateedit.utensils.balanced_pinch import pinch_motion,shell,clearance,jaw_model
from foodstateedit.utensils.rolling_contact import seating,support_record
from foodstateedit.utensils.geometry import ChopsticksSpec
from scipy.spatial.transform import Rotation


def support(cam,s,folder):
    W=cam['W'];n=cam['axes'][:,2]
    def original(t):
        return state_at(cam,t)
    if cam['kind']=='spoon':
        solve,record=seating(cam,original)
        table={}
        times=np.arange(337)/48.+7.
        for name,path in [('flat',original),('rolling',solve)]:
            states=[path(u) for u in times]
            log=[support_record(cam,t,q) for t,q in zip(times,states,strict=True)]
            angles=Rotation.from_matrix(np.stack([q[2][:3,:3] for q in states]))
            rotation=np.rad2deg((angles[1:]*angles[:-1].inv()).magnitude())
            v=cam['food']['vertices_source']
            xy=np.stack([project(apply(q[2],v),cam['K']) for q in states])
            change=np.linalg.norm(np.diff(xy,axis=0),axis=-1)
            stats=dict(unsupported=sum(row['gravity_margin_W']<0 for row in log),
                min_margin_W=min(row['gravity_margin_W'] for row in log),
                min_gap_W=min(row['min_clearance'] for row in log),samples=len(log),
                peak_substep_px=float(change.max()),max_substep_angle=float(rotation.max()),
                min_base_lift_at_first_contact_W=log[24]['base_min_W'],seated_angle=log[-1]['angle'])
            save(folder/(name+'_support.json'),dict(rows=log,stats=stats,substep_rad_to_degrees=rotation.tolist()))
            table[name]=stats
        assert table['rolling']['min_gap_W']>-1.e-8
        assert np.allclose(solve(14)[2],solve(15)[2],rtol=0,atol=1.e-8)
        print('plate/spoon support',table,flush=True)
        return solve,dict(record,support_comparison=table)
    if cam['kind']=='chopsticks':
        solve,record=pinch_motion(cam)
        cloud=shell(cam['food'],13)
        diagnostics=[]
        for name,path,gap in [('section',original,cam['tr']['opening'][15]/W),('balanced',solve,record['gap_W'])]:
            _,P,M=path(15)
            v=apply(np.linalg.solve(P,M),cloud)/W
            rods=np.stack([jaw_model(gap,sign)[1] for sign in (-1,1)])
            g=clearance(v,rods)
            diagnostics.append(dict(mode=name,cloud_points=len(v),gap_W=float(gap),tapered_shaft_min_W=g.min(1).tolist(),
                below_1e3_per_thousand=(1000*(g<-.001).mean(1)).tolist()))
        assert np.max(np.abs(diagnostics[1]['tapered_shaft_min_W']))<.001
        print('stick overlap',diagnostics,flush=True)
        return solve,dict(record,comparison=diagnostics)
    assert cam['kind']=='fork'
    tips=s['fork_tips']
    cam['mesh'],cam['tool_normals']=forged_fork(W,tips)
    assert cam['tool_normals'].shape[:2]==cam['mesh']['faces'].shape
    _,P,M=original(15)
    local=apply(np.linalg.solve(P,M),cam['food']['vertices_source'])/W
    span=np.array(axial_depth(local,cam['food']['faces'],tips))
    assert (span>=.015).sum()>=2 and span.shape==(4,)
    print('fork axial lengths',span,flush=True)
    return original,dict(prong_depth_W=span.tolist(),vertices=len(cam['mesh']['vertices']),
                         faces=len(cam['mesh']['faces']),tips=tips.tolist())


def validate(states,cam):
    W=cam['W'];n=cam['axes'][:,2]
    o=cam['origin']
    v=cam['food']['vertices_source']
    P=np.stack([q[1] for q in states])
    M=np.stack([q[2] for q in states])
    tools=np.stack([q[0]['vertices'] for q in states])
    f=states[0][0]['faces']
    assert all(np.array_equal(q[0]['faces'],f) for q in states)
    assert P.shape==M.shape==(65,4,4) and np.allclose(np.linalg.det(M[:,:3,:3]),1)
    assert np.allclose(M[:14],np.eye(4))
    link=np.linalg.solve(P[30:],M[30:])
    rigid=float(np.max(np.abs(link-link[0])))
    shape=float(np.max(np.abs(tools[30:]-tools[30])))
    rest=np.stack([apply(q,v.mean(0)) for q in M])
    h=(rest-rest[30])@n/W
    clearance=min(float(((apply(t,m)-o)@n/W).min()) for t,m in zip(P,tools,strict=True))
    assert rigid<1.e-8 and shape<1.e-8*W and clearance>0 and h[-1]>.14,(rigid,shape,clearance,h[-1])
    trajectory=dict(poses_camera=P,material_poses_camera=M,tool_vertices=tools,tool_faces=f,
                    load_attached=np.arange(65)>=30)
    return trajectory,dict(rigid_error=rigid,tool_drift=shape,min_plate_clearance_W=clearance,
                           lift_W=h.tolist(),bind_frame=30)


def build_case(k,dest,links,support_plan=support,light_model=source_light,approach_from=None):
    s,d,donors,src,seed,mask,info=native_scene(k)
    p=OUT/'photo24/conditions'/k
    folder=dest/'diagnostics'/k
    folder.mkdir(parents=True)
    a=read(p/'condition.json')
    assert a['mesh']['entity_sha256']==info['entity_sha256'] and a['archive_sha256']==sha(p/'frames.npz')
    tr=load(p/'trajectory.npz')
    cam=camera_model(s,d,tr,src,donors)
    optics=calibrate(cam,cv2.resize(donors.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0)
    material=foreground(cam)
    light=light_model(cam)
    assert np.array_equal(mask,cam['target']) and np.array_equal(cam['clean'].round().astype('uint8'),np.asarray(Image.open(p/'receiver.png')))
    motion,record=support_plan(cam,s,folder)
    def pose_at(camera,t):
        assert camera is cam
        return motion(t)
    states=[motion(i/2.) for i in range(65)]
    trajectory,report=validate(states,cam)
    print(k,'min plate clearance',report['min_plate_clearance_W'],'binding',report['rigid_error'],flush=True)
    base=np.bitwise_xor.accumulate(load(p/'frames.npz')['xor'],axis=0)
    labels=load(p/'layers.npz')
    if approach_from is None:
        clip=np.empty_like(base)
        clip[0]=src
        start=1
    else:
        # A paired motion experiment reuses every pixel strictly before binding.
        parent=OUT/approach_from/'conditions'/k
        prev=read(parent/'condition.json')
        assert sha(parent/'frames.npz')==prev['archive_sha256']
        clip=np.bitwise_xor.accumulate(load(parent/'frames.npz')['xor'],axis=0)
        assert clip.shape==base.shape and prev['mesh']['entity_sha256']==info['entity_sha256']
        start=30
        labels=load(parent/'layers.npz')
        old=load(parent/'motion65.npz')
        for field in ('poses_camera','material_poses_camera','tool_vertices'):
            assert np.array_equal(trajectory[field][:start],old[field][:start]),field
        assert sha(parent/'receiver.png')==sha(p/'receiver.png')
        record['approach_layout']=prev['layout_sha256']
    for i in range(start,65):
        clip[i],labels['labels'][i]=frame(cam,i/2.,.12,pose_at=pose_at)
    assert np.array_equal(clip[0],base[0]) and not labels['labels'][-1,mask].any()
    assert all((labels['labels'][30:]==v).any((1,2)).all() for v in (1,2))
    diff=np.mean(np.abs(clip.astype(np.int16)-base),axis=(1,2,3))
    assert diff[0]==0 and diff[32:].min()>0
    tracks,detail=correspondence(cam,labels['labels'],pose_at)
    out=links/dest.name/(k+'.npz')
    np.savez_compressed(out,labels=labels['labels'],target=mask,**tracks)
    store_native(dest,k,clip,dict(mesh=info,camera_plan=a['camera_plan'],optics=optics,material=material,
        light_fit=light,contact=record,parent_layout_sha256=a['layout_sha256'],shutter_half_in_12fps_samples=.12))
    q=dest/'conditions'/k
    save(folder/'lighting.json',light)
    save(q/'motion.json',report)
    save(q/'delta_vs_photometric.json',diff.tolist())
    np.savez_compressed(q/'layers.npz',**labels)
    np.savez_compressed(q/'motion65.npz',**trajectory)
    np.savez_compressed(q/'model.npz',**cam['food'])
    Image.fromarray(cam['clean'].round().astype('uint8')).save(q/'receiver.png')
    assert sha(p/'receiver.png')==sha(q/'receiver.png')
    print(k,'max control delta',float(diff.max()),'track coverage',min(detail['valid_points']),flush=True)
    return dict(sha256=sha(out),layout_sha256=read(q/'condition.json')['layout_sha256'],**detail)


def build():
    out=OUT/'seated24'
    links=OUT/'contact_links'
    init(out,65,24,'Same selected solid. Curved steel, balanced shaft contacts, gravity-loaded spoon.')
    (links/out.name).mkdir(parents=True)
    results={k:build_case(k,out,links) for k in KEYS}
    save(links/'masks.json',{out.name:results})


if __name__=='__main__':
    assert __debug__
    build()
