"""Contact yield, constant-volume carried shape and clearance from neighbours."""
from prepare_gliding_pickup import (prongs,supported,carry,np,OUT,KEYS,init,load,save,read,build_case,
    apply,project,axes,shell,axial_depth)
from foodstateedit.utensils.pressure_contact import (isochoric,solid_center,
    squeeze,avoid,neighbour_points,gap)
from foodstateedit.video.photo_transport import source_light


def spring(cam,s,folder):
    base,info=prongs(cam,s,folder)
    C=solid_center(cam['food'])
    n=cam['axes'][:,2]
    B=C-n*((C-cam['origin'])@n)
    contact=base(info['onset12'])[1]
    axis=contact[:3,0]
    remaining=(base(14.)[1][:3,3]-contact[:3,3])@axis
    assert 0<remaining<.075*cam['W']
    def press(t):
        mesh,P,_=base(t)
        q=np.clip((P[:3,3]-contact[:3,3])@axis/remaining,0.,1.)
        # Compliant indentation during insertion; the relaxed volume is restored
        # before transport. Peak strain is a geometric prior, not a force estimate.
        return mesh,P,isochoric(n,B,1.-.05*16*(q*(1.-q))**2)
    old=read(folder/'penetration.json')
    F=cam['food']
    depths=[]
    for t in old['frame12']:
        _,P,M=press(t)
        v=apply(np.linalg.solve(P,M),F['vertices_source'])/cam['W']
        depths.append(axial_depth(v,F['faces'],s['fork_tips']))
    delta=np.array(depths)-np.array(old['depth_W'])
    assert np.abs(delta).max()>0 and np.min(np.diff(depths,axis=0))>=-1.e-6
    assert np.allclose(delta[-1],0) and (np.asarray(depths[-1])>=.015).sum()>=2
    save(folder/'penetration_yield.json',dict(frame12=old['frame12'],depth_W=depths))
    return press,dict(info,peak_compression=.05,depth_change_W=float(np.abs(delta).max()))


def grasp(cam,folder,press):
    path,info=press(cam)
    cloud=shell(cam['food'],13)
    W=cam['W']
    # Resolve the entire press even when the free opening varies with the bite.
    regular=np.linspace(3.,14.,353)
    contact_times=np.linspace(info['pressure_begin12'],14.,65)
    steps=np.unique(np.r_[regular,contact_times])
    assert len(contact_times)==65 and np.all(np.diff(contact_times)>0)
    values=[]
    for t in steps:
        mesh,P,M=path(t)
        Y=apply(np.linalg.solve(P,M),cloud)/W
        rods=axes(mesh,W)
        values.append([t,*[gap(Y,r,np.zeros(3)) for r in rods],
                       np.linalg.norm(rods[1,0]-rods[0,0])-.018,np.linalg.det(M[:3,:3])])
    samples=np.array(values)
    bound=samples[steps>=info['pressure_begin12'],1:3]
    pressure_test=[float(info['pressure_begin12']),len(bound),np.min(bound,0).tolist(),np.max(bound,0).tolist()]
    print('pressure onset12, count, bounds',pressure_test,flush=True)
    assert len(bound)>40 and np.max(np.abs(bound))<.0005,pressure_test
    assert samples[:,1:3].min()>-.0005 and np.diff(samples[:,3]).max()<1.e-9
    assert np.abs(samples[:,4]-1.).max()<1.e-10
    rigid_width=info['gap_W']
    assert 0<samples[-1,3]<rigid_width
    stats=dict(contact_start=info['pressure_begin12'],samples=len(steps),contact_samples=len(bound),
               maximum_pressure_gap_W=float(np.abs(bound).max()),min_gap_W=float(samples[:,1:3].min()),
               rigid_width_W=rigid_width,pressed_width_W=float(samples[-1,3]))
    print('pressure',stats,flush=True)
    save(folder/'pressure.json',dict(columns=['t12','fixed_W','moving_W','width_W','det'],rows=values,stats=stats))
    return path,dict(info,pressure_check=stats)


def insert(cam,s,folder,*,moment=0.):
    pts=neighbour_points(cam,s)
    def route(camera,tool):
        result,info=avoid(camera,tool,pts)
        save(folder/'neighbours.json',info)
        return result
    path,summary=supported(cam,folder,path=route,moment=moment)
    notes=read(folder/'neighbours.json')
    stat={k:notes[k] for k in ('neighbour_count','old_max_intrusion_W','new_max_intrusion_W',
                              'min_interleaved_gap_W','peak_rise_W')}
    print('receiver cloud',stat,flush=True)
    return path,dict(summary,neighbours=stat)


def develop(cam,s,folder,press=squeeze):
    if cam['kind']=='spoon':
        path,stats=insert(cam,s,folder)
    elif cam['kind']=='chopsticks':
        path,stats=grasp(cam,folder,press)
    else:
        assert cam['kind']=='fork'
        path,stats=spring(cam,s,folder)
    trajectory=carry(cam,path)
    k=folder.name
    ref=load(OUT/'glide24/conditions'/k/'motion65.npz')
    F=cam['food']
    v=F['vertices_source']
    old=np.stack([project(apply(M,v),cam['K']) for M in ref['material_poses_camera']])
    samples=[trajectory(t/2.) for t in range(65)]
    new=np.stack([project(apply(M,v),cam['K']) for _,_,M in samples])
    above=np.array([((apply(M,v)-cam['origin'])@cam['axes'][:,2]).min()/cam['W'] for _,_,M in samples])
    offsets=np.linalg.norm(new-old,axis=2)
    assert offsets[:15].max()<1.e-6 and offsets.max()>0 and above.min()>-1.e-6,(offsets.max(),above.min())
    change=dict(max_change_px=float(offsets.max()),maximum_mean_px=float(offsets.mean(1).max()),
                peak_frame=int(offsets.mean(1).argmax()),min_plate_gap_W=float(above.min()))
    print(k,change,flush=True)
    save(folder/'change.json',dict(mean_px=offsets.mean(1).tolist(),plate_gap_W=above.tolist(),**change))
    return trajectory,dict(stats,change=change)


def prepare(label,summary,solve,illumination=source_light):
    dest=OUT/label
    init(dest,65,24,summary)
    links=OUT/(label+'_links')
    (links/dest.name).mkdir(parents=True)
    results={k:build_case(k,dest,links,solve,illumination) for k in KEYS}
    save(links/'masks.json',{dest.name:results})


if __name__=='__main__':
    assert __debug__
    prepare('yield24','Isochoric compression under contact and obstacle-aware lifting.',develop)
