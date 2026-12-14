"""Only controls are changed here. The same checker is used before the GPU run."""
from prepare_seated_pickup import (np,OUT,KEYS,read,save,sha,init,load,build_case,apply,project,Rotation,
    support_record,pinch_motion,shell,clearance,forged_fork,axial_depth)
from foodstateedit.utensils.swept_spoon import spoon_shell,glide,full_support,lip_path
from foodstateedit.utensils.swept_pinch import approach,axes
from foodstateedit.utensils.continuous_carry import pierce,carry


def supported(cam,folder,path=lip_path,*,moment=0.):
    tool,N=spoon_shell(cam['W'])
    cam['tool_normals']=N
    motion,record=glide(cam,tool,path=path,moment=moment)
    contact=full_support(cam,tool)
    times=7.+np.arange(337)/48
    states=[motion(t) for t in times]
    rows=[support_record(cam,t,z,contact) for t,z in zip(times,states,strict=True)]
    R=Rotation.from_matrix(np.stack([z[2][:3,:3] for z in states]))
    q=np.rad2deg((R[1:]*R[:-1].inv()).magnitude())
    q24=np.rad2deg((R[24::24]*R[:-24:24].inv()).magnitude())
    pts=cam['food']['vertices_source']
    xy=np.stack([project(apply(z[2],pts),cam['K']) for z in states])
    diff=np.linalg.norm(np.diff(xy,axis=0),axis=-1)
    stats=dict(samples=len(rows),support_geometry='full meshes with plate-normal separation',
        peak_substep_px=float(diff.max()),max_substep_angle=float(q.max()),max_video_angle=float(q24.max()),
        min_gap_W=min(r['min_clearance'] for r in rows),min_margin_W=min(r['gravity_margin_W'] for r in rows),
        unsupported=sum(r['gravity_margin_W']<0 for r in rows),seated_angle=rows[-1]['angle'])
    print('full support',stats,flush=True)
    save(folder/'solid_support.json',dict(rows=rows,stats=stats,substep_rad_to_degrees=q.tolist()))
    assert stats['min_gap_W']>-1.e-8 and stats['unsupported']==0
    return motion,dict(record,support=stats)


def closing(cam,folder):
    base,record=pinch_motion(cam)
    new,adjust=approach(cam,base)
    cloud=shell(cam['food'],13)
    W=cam['W']
    t=np.arange(3.,14.01,1/32)
    def profile(path):
        rows=[]
        for x in t:
            tool,P,M=path(x)
            points=apply(np.linalg.solve(P,M),cloud)/W
            rods=axes(tool,W)
            g=clearance(points,rods).min(1)
            rows.append([x,*g,np.linalg.norm(rods[1,0]-rods[0,0])-.018])
        return np.asarray(rows)
    old,updated=profile(base),profile(new)
    stats=dict(points=len(cloud),samples=len(t),old_min_W=old[:,1:3].min(0).tolist(),
        new_min_W=updated[:,1:3].min(0).tolist(),offset_W=max(adjust['adjustment_W']),
        old_intervals=int((old[:,1:3].min(1)<-.001).sum()),new_intervals=int((updated[:,1:3].min(1)<-.001).sum()))
    save(folder/'approach.json',dict(columns=['frame12','fixed_W','moving_W','opening_W'],
         old=old.tolist(),solved=updated.tolist(),stats=stats))
    print('shaft path',stats,flush=True)
    assert np.allclose(old[:,3],updated[:,3]) and updated[:,1:3].min()>-.0005
    assert np.all(np.diff(updated[:,3])<1.e-10) and np.abs(updated[-1,1:3]).max()<.0005
    return new,dict(record,correction=adjust,trajectory_gap=stats)


def prongs(cam,s,folder):
    tips=s['fork_tips']
    cam['mesh'],cam['tool_normals']=forged_fork(cam['W'],tips)
    motion=pierce(cam)
    t=np.linspace(6.,14.,97)
    F=cam['food']
    lengths=[]
    for u in t:
        mesh,P,M=motion(u)
        v=apply(np.linalg.solve(P,M),F['vertices_source'])/cam['W']
        lengths.append(axial_depth(v,F['faces'],tips))
    lens=np.asarray(lengths)
    save(folder/'penetration.json',dict(frame12=t.tolist(),depth_W=lengths))
    assert lens.shape==(len(t),4) and np.min(np.diff(lens,axis=0))>-1.e-6
    assert (lens[-1]>=.015).sum()>=2 and lens[t<=9].max()==0
    print('prong lengths',lens[-1],flush=True)
    return motion,dict(tips=tips.tolist(),prong_depth_W=lengths[-1],onset12=float(t[(lens>0).any(1)][0]))


def swept(cam,s,folder):
    if cam['kind']=='spoon':
        new,record=supported(cam,folder)
    elif cam['kind']=='chopsticks':
        new,record=closing(cam,folder)
    else:
        assert cam['kind']=='fork'
        new,record=prongs(cam,s,folder)
    motion=carry(cam,new)
    idx=KEYS[['fork','chopsticks','spoon'].index(cam['kind'])]
    old=load(OUT/'seated24/conditions'/idx/'motion65.npz')
    summary={}
    C=cam['food']['vertices_source'].mean(0)
    def trace(P,M):
        tool=project(P[:,:3,3],cam['K'])
        xy=project(M[:,:3,:3]@C+M[:,:3,3],cam['K'])
        entry=tool[:29]
        after=xy[30:]
        return {part:[float(np.linalg.norm(np.diff(track,n=i,axis=0),axis=1).max()) for i in (1,2,3)]
                for part,track in [('tip_origin',entry),('food_center',after)]}
    poses=[motion(i/2) for i in range(65)]
    summary['seated24']=trace(old['poses_camera'],old['material_poses_camera'])
    summary['glide24']=trace(*[np.stack([p[i] for p in poses]) for i in [1,2]])
    save(folder/'pose_derivatives.json',dict(summary,units=['px/frame','px/frame^2','px/frame^3']))
    print(idx,summary,flush=True)
    return motion,record


if __name__=='__main__':
    assert __debug__
    dest=OUT/'glide24'
    init(dest,65,24,'Swept-solid contacts, clamped carrying curve through the fixed poses.')
    links=OUT/'glide_links'
    (links/dest.name).mkdir(parents=True)
    results={k:build_case(k,dest,links,swept) for k in KEYS}
    save(links/'masks.json',{dest.name:results})
