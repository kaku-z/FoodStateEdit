"""Re-render the control stream after binding. No decoded model frame is read or edited."""
from solve_ray_motion import (read,load,prepare,save,sha,calibrated_scene,spoon_shell,forged_fork,
       cv2,Image,np,Path,sys,motion_state,curve,calibrate,chromatic_scale,foreground,finish,complete_surfaces,frame)


from lift_clock import time_map,plans
from retime_lift import current


def render(src,base_geometry,folder):
    item,=[r for r in plans() if r['key']==folder.name]
    old,rotation=current(item)
    clock=folder.parent/'clock.json'
    assert sha(clock)==read(folder/'orientation.json')['clock']
    trace=read(folder/'orientation.json')
    prior=read(old/'complete.json')
    kind=prior['tool']
    assert prior['control_sha256']==sha(old/'control.npz')
    assert trace['old_sha256']==sha(old/'motion.npz')
    assert trace['new_sha256']==sha(folder/'motion.npz')
    keys,x,s,target=prepare(src,kind,folder/'render_input')
    assert keys==prior['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    m=load(old/'motion.npz')
    tool=motion_state(m,30)[0]
    if kind in ('fork','spoon'):
        mesh,normals=forged_fork(cam['W'],s['fork_tips']) if kind=='fork' else spoon_shell(cam['W'])
        assert np.array_equal(mesh['faces'],tool['faces']) and np.allclose(mesh['vertices'],tool['vertices'])
        cam['mesh']=mesh
        cam['tool_normals']=normals
    else:
        assert kind=='chopsticks'
    t=curve(cam,load(base_geometry/'motion.npz'),read(base_geometry/'withdraw.json'))
    def sample(q,origin,span):
        def state(camera,stamp):
            assert camera is cam and origin<=stamp<=32.2
            P,M,d=t(time_map(min(1.,(stamp-origin)/span),q),theta)
            return tool,P[0],M[0]
        return state
    theta=np.array(trace['theta'])
    assert np.array_equal(theta,np.array(rotation['theta']))
    coeff=np.array(read(clock)['d'])
    new=sample(coeff,14.,16.)
    base=sample(np.ones_like(coeff),15.,15.)
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    optics=calibrate(cam,plate,profile=chromatic_scale)
    tex=foreground(cam)
    lighting=finish(cam,rgb=True)
    lighting['surfaces']=complete_surfaces(cam,s['state'])
    ctl=load(old/'control.npz')
    original=np.bitwise_xor.accumulate(ctl['xor'],axis=0)
    assert original.shape==(65,480,640,3) and np.array_equal(original[0],x['photo'])
    clip,labels=original.copy(),ctl['labels'].copy()
    err=[]
    for i in [40,60]:
        b,seg=frame(cam,i/2.,.12,pose_at=base)
        d=np.abs(b.astype('int16')-original[i])
        err.append(dict(frame=i,mean=float(d.mean()),max=int(d.max()),seg=int((seg!=labels[i]).sum())))
        print('control reproduction',err[-1],flush=True)
        assert d.mean()<.0002 and d.max()<=1 and np.array_equal(seg,labels[i]),err
    for i in range(29,65):
        clip[i],labels[i]=frame(cam,i/2.,.12,pose_at=new)
    assert np.array_equal(clip[:29],original[:29]) and np.array_equal(clip[61:],original[61:])
    assert np.all((labels[29:]==2).any((1,2))) and np.all((labels[29:]==1).any((1,2)))
    assert not labels[-1,x['target']].any()
    d=np.abs(clip.astype('int16')-original)
    active=np.any(d>0,axis=-1)
    pixels=int(active.sum())
    assert pixels>0 and lighting['finish']['samples']>0
    tau=lighting['surfaces']['side']
    assert tau['visible_samples']>tau['nonzero']>0 and tau['absolute_change']>0
    delta=float(d[active].mean())
    assert delta>0
    print('control changes',pixels,'delta_l1 active',delta,'whole',float(d.mean()),flush=True)
    np.savez_compressed(folder/'control.npz',xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels)
    Image.fromarray(np.vstack([np.hstack(list(arr[[36,44,60]])) for arr in (original,clip)])).save(folder/'control.jpg',quality=96)
    save(folder/'complete.json',dict(request=keys,tool=kind,relative_volume_error=trace['relative_volume_error'],
        binding=trace['binding'],optics=optics,texture=tex,radiance=lighting,reproduction=err,
        mean_delta_l1=float(d.mean()),active_delta_l1=delta,changed_pixels=pixels,active=active.sum((1,2)).tolist(),
        control_sha256=sha(folder/'control.npz'),prior_sha256=prior['control_sha256']))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cv2.setNumThreads(1)
    render(*(Path(x) for x in sys.argv[1:]))
