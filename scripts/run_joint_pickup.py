"""Plan from the observed scene without an old trajectory, an old pose, or an image identifier."""
import argparse
from run_pickup_scene import (prepare,emit,transfer,camera_model,save,Path,cv2,np,
                              equilibrium,grasp,spring,insert)
from foodstateedit.video.native_pickup import calibrated_scene
from foodstateedit.video.pickup_environment import chromatic_scale
from foodstateedit.utensils.joint_camera import load_preview,withdraw,along_path
from foodstateedit.utensils.shaft_obstacles import check_path
from foodstateedit.utensils.pinch_view import capacity_curve


def solve(src,kind,out):
    keys,x,s,target=prepare(src,kind,out)
    distance=cv2.resize(x['distance'],(640,480))*5/3
    print('stage 1 / grasp and approach',kind,flush=True)
    if kind=='chopsticks':
        cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
        preview=load_preview(cam,distance)
        cam['tr']=dict(material_poses_camera=preview)
        np.save(out/'nominal_load.npy',preview)
        engage,stats=grasp(cam,out,lambda c:equilibrium(c,s,True,screen=True))
    else:
        placements=None
        if kind=='spoon':
            from foodstateedit.utensils.spoon_seating import seats
            scene=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
            placements=seats(scene,s)
        tr,fit=transfer(**s,check_stroke=True,placements=placements)
        save(out/'initial.json',fit)
        cam=camera_model(s,dict(target=target),tr,x['photo'],x['support'])
        if kind=='fork':
            engage,stats=spring(cam,s,out)
        else:
            assert kind=='spoon'
            engage,stats=insert(cam,s,out)
    save(out/'engage.json',stats)
    assert np.array_equal(cam['target'],x['target'])
    print('stage 2 / joint endpoint',flush=True)
    motion,record=withdraw(cam,engage,distance)
    print('selected',record,flush=True)
    if kind=='chopsticks':
        record['minimum_exit_gap_px']=along_path(cam,motion)
        clearance=check_path(cam,s,motion)
        beta=capacity_curve(cam,[motion(i*.5) for i in range(30,65)])
        print('final shaft clearances',clearance['minimum'],'support minima',beta.min(1),flush=True)
        assert min(clearance['minimum'])>0. and beta.min()>0.,(clearance['minimum'],beta.min(1))
        record.update(support_min=beta.min(1).tolist(),neighbour_min=clearance['minimum'])
        save(out/'bound_contact.json',dict(capacity=beta.tolist(),obstacles=clearance))
    def sample(camera,t):
        assert camera is cam
        return motion(t)
    save(out/'withdraw.json',record)
    emit(cam,keys,x,out,sample,record,profile=chromatic_scale,unseen=s['state'])


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('kind',choices=['spoon','fork','chopsticks'])
    p.add_argument('out',type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    solve(a.src,a.kind,a.out)
