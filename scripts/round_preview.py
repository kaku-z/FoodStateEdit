"""Independent geometry-only experiment with the locked f0..64 fork motion."""
import sys
from pathlib import Path
import numpy as np
from ray_batch import T
from run_pickup_scene import (load,read,save,prepare,emit,transfer,sha,cv2,camera_model,
                               spring,calibrate,foreground,finish,Image,frame,chromatic_scale)
from ray_lift import curve
from foodstateedit.video.pickup_unseen import complete_surfaces
from foodstateedit.video.native_pickup import calibrated_scene
from foodstateedit.utensils.natural_motion import apply
from measure_right_contact_events import axial_depth
from ray_sheets import crop,viewport


def setup(src,base,out,shape_dir):
    old=T/'grid1'/base.name
    keys,x,s,target=prepare(src,'fork',out)
    info=read(shape_dir/'shape.json')
    assert keys==info['geometry'] and sha(shape_dir/'back.npz')==info['sha256']
    tr,_=transfer(**s,check_stroke=True,placements=None)
    cam=camera_model(s,dict(target=target),tr,x['photo'],x['support'])
    press,record=spring(cam,s,out)
    assert record==read(old/'engage.json')
    prior=load(old/'motion.npz')
    path=curve(cam,prior,read(old/'withdraw.json'))
    theta=np.array(read(base/'orientation.json')['theta'])
    mesh=press(15.)[0]
    orig=load(base/'motion.npz')
    def state(camera,t):
        if t<=15.:
            return press(t)
        R,M,z=path(min(1.,(t-15.)/15.),theta)
        return mesh,R[0],M[0]
    for i in range(65):
        b,P,M=state(cam,i/2)
        assert np.max(abs(orig['poses_camera'][i]-P))<1.e-8
        assert np.max(abs(orig['material_poses_camera'][i]-M))<1.e-8
        assert np.array_equal(orig['tool_faces'],b['faces']) and np.array_equal(orig['tool_vertices'][i],b['vertices'])
    back=load(shape_dir/'back.npz')
    original=read(out/'penetration_yield.json')
    intrusion=[]
    for t in original['frame12']:
        _,P,M=press(t)
        y=apply(np.linalg.solve(P,M),back['vertices_source'])/s['W']
        intrusion.append(axial_depth(y,back['faces'],s['fork_tips']))
    err=float(np.max(abs(np.array(intrusion)-original['depth_W'])))
    assert err<1.e-7,err
    save(out/'profile.json',dict(sampled_chords=len(intrusion),max_depth_delta_W=err,
          back_sha256=sha(shape_dir/'back.npz'),prior_sha256=sha(base/'motion.npz')))
    new=calibrated_scene(dict(s,model=back),dict(target=target),x['photo'],x['support'])
    assert np.array_equal(new['target'],cam['target']) and np.array_equal(cam['target'],x['target'])
    # The background remains on the true support, not on the moving rounded underside.
    new.update(bg_depth=cam['bg_depth'],mesh=mesh,tool_normals=cam['tool_normals'])
    return new,state,x,s,dict(keys,**{'back.npz':info['sha256']})

def preview(src,base,shape):
    out=shape/'preview'
    cam,sample,x,s,keys=setup(src,base,out,shape)
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    finish(cam,rgb=True)
    complete_surfaces(cam,s['state'])
    orig=load(base/'control.npz')
    clip=np.bitwise_xor.accumulate(orig['xor'],axis=0)
    ids=[24,36,44,51,63]
    canvas=Image.new('RGB',(236*len(ids),354),'white')
    values=[]
    for col,i in enumerate(ids):
        b,seg=frame(cam,i/2.,.12,pose_at=sample)
        old=orig['labels'][i]
        r=viewport([orig['labels']],i)
        mask=(old==1)|(seg==1)
        delta=abs(b.astype(np.int16)-clip[i])
        values.append(dict(f=i,area=int(mask.sum()),prior_only=int(((old==1)&(seg!=1)).sum()),
                   new_only=int(((seg==1)&(old!=1)).sum()),delta_food=float(delta[mask].mean())))
        for row,im in enumerate([clip[i],b]):
            canvas.paste(crop(im,r,236),(236*col,177*row))
    canvas.save(out/'pair.jpg',quality=97,subsampling=0)
    save(out/'delta.json',values)
    print(base.name,values[-1],flush=True)
    assert values[-1]['delta_food']>0.
    

if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    preview(*map(Path,sys.argv[1:]))
