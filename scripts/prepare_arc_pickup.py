"""Keep the same attack and grip while changing the 3D withdrawal after binding."""
from prepare_seated_pickup import OUT,KEYS,load,save,read,init,build_case,cv2,apply,project,np
from foodstateedit.utensils.wrist_lift import lift,solid_center
from foodstateedit.video.pickup_radiance import illumination
from prepare_gliding_pickup import spoon_shell,forged_fork

PARENT='legible24'


def arc(cam,s,folder):
    p=OUT/PARENT/'conditions'/folder.name
    old=load(p/'motion65.npz')
    # The motion archive contains positions, not the continuous corner normals.
    if cam['kind'] in ('fork','spoon'):
        if cam['kind']=='fork':
            tool,N=forged_fork(cam['W'],s['fork_tips'])
        else:
            tool,N=spoon_shell(cam['W'])
        assert np.array_equal(tool['vertices'],old['tool_vertices'][30])
        assert np.array_equal(tool['faces'],old['tool_faces'])
        assert N.shape==(len(old['tool_faces']),3,3) and np.isfinite(N).all()
        cam['tool_normals']=N
        cam['mesh']=tool
    else:
        assert cam['kind']=='chopsticks'
    dist=cv2.resize(s['distance_to_other'],(640,480))*5/3
    path,record=lift(cam,old,dist)
    def sample(t):
        if t>14.5:
            return path(t)
        i=int(round(2*t))
        assert abs(2*t-i)<1.e-8 and 0<=i<30
        return (dict(vertices=old['tool_vertices'][i],faces=old['tool_faces']),
                old['poses_camera'][i],old['material_poses_camera'][i])
    old_pos=old['material_poses_camera']
    pos=np.stack([sample(t/2.)[2] for t in range(65)])
    assert np.array_equal(pos[:30],old_pos[:30]) and np.max(abs(pos[31:]-old_pos[31:]))>0
    center=solid_center(cam['food'])
    traces={}
    for name,motion in [(PARENT,old_pos),('lift24',pos)]:
        world=(motion[:,:3,:3]@center+motion[:,:3,3])
        uv=project(world,cam['K'])
        t=(world-world[30])@cam['axes'][:,2]/cam['W']
        v=np.linalg.norm(np.diff(world,axis=0),axis=1)/cam['W']*24
        jerk=np.linalg.norm(np.diff(world[28:],n=3,axis=0),axis=1)/cam['W']*24**3
        assert v[-1]<1.e-6
        traces[name]=dict(xy=uv.tolist(),height=t.tolist(),speed_per_second=v.tolist(),
                          max_accel_change=float(jerk.max()),rms_jerk=float(np.sqrt(np.mean(jerk**2))),
                          end_height_W=float(t[-1]),peak_speed_per_second=float(v[30:].max()))
    print(folder.name,record,flush=True)
    save(folder/'withdrawal.json',dict(plan=record,traces=traces))
    return sample,dict(legible24=read(p/'condition.json')['contact'],lift=record)


def prepare():
    d=OUT/'lift24'
    init(d,65,24,'Higher lift, three minimum-jerk clocks for translation and wrist, same grip as legible24.')
    links=OUT/'lift24_links'
    (links/d.name).mkdir(parents=True)
    rows={}
    for k in KEYS:
        rows[k]=build_case(k,d,links,arc,illumination,approach_from=PARENT)
        def rgb(model):
            x=load(model/'conditions'/k/'frames.npz')['xor']
            return np.bitwise_xor.accumulate(x,axis=0)
        delta=np.abs(rgb(d).astype('int16')-rgb(OUT/PARENT)).mean((1,2,3))
        assert delta[:30].max()==0. and delta[30]<.01 and delta[31:].min()>0
        print('binding shutter mean absolute delta',delta[30],flush=True)
        print(k,'max delta',float(delta.max()),'end',float(delta[-1]),flush=True)
        save(d/'diagnostics'/k/'delta_vs_legible.json',delta.tolist())
    save(links/'masks.json',{d.name:rows})


if __name__=='__main__':
    assert __debug__
    prepare()
