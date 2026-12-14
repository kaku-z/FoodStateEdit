"""Replan a new grasp from a calibrated scene, without any prior utensil, path, or event pictures."""
import argparse
from prepare_projected_pickup import np, cv2, load, read, save, sha, axial_depth, Path, Image
from prepare_projected_pickup import frame_mesh
from foodstateedit.utensils.camera_carry import plan_camera
from prepare_yield_pickup import insert, grasp, spring, carry
from prepare_seated_pickup import validate
from foodstateedit.utensils.geometry import utensil_mesh
from foodstateedit.utensils.transfer_path import transfer
from foodstateedit.utensils.equilibrium_pinch import equilibrium
from foodstateedit.utensils.wrist_lift import lift
from foodstateedit.video.native_pickup import camera_model, frame
from foodstateedit.video.pickup_finish import finish
from foodstateedit.video.pickup_environment import calibrate,edge_scale,chromatic_scale
from foodstateedit.video.photo_transport import foreground
from foodstateedit.conservation.rigid_state import triangle_volume
from foodstateedit.video.contour_render import raster_depth_normal


def prepare(src,kind,out):
    out.mkdir(parents=True)
    keys=read(src/'identity.json')
    for key in ('scene.npz','surface.npz'):
        assert sha(src/key)==keys[key]
    save(out/'request.json',dict(kind=kind,input_sha256=keys))
    x=load(src/'scene.npz')
    material=load(src/'surface.npz')
    W=float(x['W'])
    assert W>0 and x['photo'].shape==(480,640,3) and x['photo'].dtype==np.uint8
    assert x['depth'].shape==x['support'].shape==x['distance'].shape==(288,384)
    assert np.isfinite(x['depth']).all() and x['depth'].min()>0
    assert x['target'].shape==(480,640) and x['target'].dtype==x['support'].dtype==bool
    assert x['target'].sum()>100 and x['support'].sum()>100
    state=dict(intrinsics=x['K'],T_plate=x['plate'],original_depth=x['depth'])
    tool=utensil_mesh(kind,scale=W)
    tips=tool['keypoints']['tine_tips']/W if kind=='fork' else np.empty((0,3))
    s=dict(model=material,kind=kind,mesh=tool,state=state,W=W,distance_to_other=x['distance'],
           fork_tips=tips,axial_depth=axial_depth)
    target=np.isfinite(raster_depth_normal(material['vertices_source'],material['faces'][material['bottom_faces']],state['intrinsics'],384,288)[0])
    y,u=np.mgrid[:288,:384]
    rays=np.stack([u+.5,y+.5,np.ones_like(y)],-1)@np.linalg.inv(x['K']).T
    o,n=x['plate'][:3,3],x['plate'][:3,2]
    state['after_depth']=np.where(target,(o@n)/(rays@n),x['depth'])
    assert (state['after_depth']>0).all() and np.isfinite(state['after_depth']).all()
    return keys,x,s,target


def solve(src,kind,out):
    keys,x,s,target=prepare(src,kind,out)
    material=s['model'];W=s['W'];state=s['state']
    print('stage 1 / initial grasp',kind,flush=True)
    tr,fit=transfer(**s)
    tr,view=plan_camera(kind,tr,frame_mesh(s,tr,15),material,target,state,W,x['distance'])
    save(out/'initial.json',dict(initial=fit,camera=view))
    cam=camera_model(s,dict(target=target),tr,x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    print('stage 2 / continuous engagement',flush=True)
    if kind=='fork':
        engage,stats=spring(cam,s,out)
    elif kind=='chopsticks':
        engage,stats=grasp(cam,out,lambda c:equilibrium(c,s,True,screen=True))
    else:
        assert kind=='spoon'
        engage,stats=insert(cam,s,out)
    save(out/'engage.json',stats)
    print('stage 3 / rigid transfer',flush=True)
    prior=carry(cam,engage)
    path,check=validate([prior(i/2.) for i in range(65)],cam)
    withdraw,record=lift(cam,path,cv2.resize(x['distance'],(640,480))*5/3)
    def sample(camera,t):
        assert camera is cam
        return withdraw(t) if t>14.5 else prior(t)
    emit(cam,keys,x,out,sample,record)


def emit(cam,keys,x,out,sample,record,*,profile=edge_scale,unseen=None):
    kind=cam['kind']
    material=cam['food']
    poses=[sample(cam,i/2) for i in range(65)]
    motion,measure=validate(poses,cam)
    np.savez_compressed(out/'motion.npz',**motion)
    mesh=material['vertices_source']
    volume=triangle_volume(mesh,material['faces'])
    moved=motion['material_poses_camera']
    v=[triangle_volume(mesh@M[:3,:3].T+M[:3,3],material['faces']) for M in moved]
    gap=float(np.max(np.abs(np.array(v)/volume-1.)))
    assert gap<1.e-8,(volume,gap)
    print('stage 4 / scene lighting',flush=True)
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    optics=calibrate(cam,plate,profile=profile)
    tex=foreground(cam)
    lighting=finish(cam,rgb=profile is chromatic_scale)
    if unseen is not None:
        from foodstateedit.video.pickup_unseen import complete_surfaces
        lighting['surfaces']=complete_surfaces(cam,unseen)
        print('receiver',lighting['surfaces']['source'],flush=True)
    print('stage 5 / control frames',flush=True)
    clip=np.empty((65,480,640,3),np.uint8)
    labels=np.zeros((65,480,640),np.uint8)
    clip[0]=x['photo']
    labels[0]=x['target']
    for i in range(1,65):
        clip[i],labels[i]=frame(cam,i/2.,.12,pose_at=sample)
    assert np.all((labels[30:]==2).any((1,2))) and np.all((labels[30:]==1).any((1,2)))
    assert not labels[-1,x['target']].any(),'source still occluded at final frame'
    delta=float(np.abs(clip[1:].astype('int16')-clip[0]).mean())
    assert delta>0. and lighting['finish']['samples']>0
    if unseen is not None:
        t=lighting['surfaces']['side']
        print('unseen surface samples',t,flush=True)
        assert t['visible_samples']>t['nonzero']>0 and t['absolute_change']>0
        t['local_delta_l1']=t['absolute_change']/(3*t['nonzero'])
    np.savez_compressed(out/'control.npz',xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels)
    Image.fromarray(np.vstack([np.hstack(list(clip[ii])) for ii in ([0,18,27],[30,44,64])])).save(out/'control.jpg',quality=96)
    save(out/'complete.json',dict(request=keys,tool=kind,relative_volume_error=gap,binding=measure,
         lift=record,mean_delta_l1=delta,control_sha256=sha(out/'control.npz'),
         optics=optics,texture=tex,radiance=lighting))
    print('control ready',kind,'volume error',gap,'frame delta',delta,flush=True)


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('kind',choices=['spoon','fork','chopsticks'])
    p.add_argument('out',type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    solve(a.src,a.kind,a.out)
