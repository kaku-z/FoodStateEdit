"""Replan only the spoon with nonpenetration plus contact-hull constraints."""
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from run_joint_pickup import prepare,emit,transfer,camera_model,save,calibrated_scene,withdraw,chromatic_scale
from prepare_yield_pickup import neighbour_points,avoid
from prepare_gliding_pickup import apply,project,support_record,glide,spoon_shell,full_support
from foodstateedit.utensils.spoon_seating import seats
from pressure_projection import balance,contact_clock


def verify(cam,tool,motion):
    U=7.+np.arange(337)/48.
    states=[motion(t) for t in U]
    support=full_support(cam,tool)
    rows=[support_record(cam,t,z,support) for t,z in zip(U,states,strict=True)]
    R=Rotation.from_matrix(np.stack([z[2][:3,:3] for z in states]))
    dtheta=np.rad2deg((R[1:]*R[:-1].inv()).magnitude())
    angle=np.rad2deg((R[24::24]*R[:-24:24].inv()).magnitude())
    V=cam['food']['vertices_source']
    xy=np.stack([project(apply(z[2],V),cam['K']) for z in states])
    diff=np.linalg.norm(np.diff(xy,axis=0),axis=-1)
    stats=dict(samples=len(rows),peak_substep_px=float(diff.max()),max_substep_angle=float(dtheta.max()),
        max_video_angle=float(angle.max()),min_gap_W=min(r['min_clearance'] for r in rows),
        min_margin_W=min(r['gravity_margin_W'] for r in rows),
        unsupported=sum(r['gravity_margin_W']<0 for r in rows),seated_angle=rows[-1]['angle'])
    return dict(rows=rows,stats=stats,substep_rad_to_degrees=dtheta.tolist())


def resolve(src,out):
    keys,x,s,target=prepare(src,'spoon',out)
    camera=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    placements=seats(camera,s)
    tr,fit=transfer(**s,check_stroke=True,placements=placements)
    save(out/'initial.json',fit)
    cam=camera_model(s,dict(target=target),tr,x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    tool,cam['tool_normals']=spoon_shell(cam['W'])
    points=neighbour_points(cam,s)
    def poses(camera,mesh):
        path,info=avoid(camera,mesh,points)
        save(out/'neighbours.json',info)
        return path
    old,stats=glide(cam,tool,path=poses)
    before=verify(cam,tool,old)
    save(out/'nominal_support.json',before)
    engage,trace=balance(cam,tool,old,stats['start_contact'])
    save(out/'projection.json',trace)
    static=verify(cam,tool,engage)
    assert static['stats']['unsupported']==0
    save(out/'before_clock.json',static)
    engage,clock=contact_clock(engage,stats['start_contact'],cam['W'])
    save(out/'seating_clock.json',clock)
    after=verify(cam,tool,engage)
    save(out/'solid_support.json',after)
    print('fixed support',after['stats'],flush=True)
    assert after['stats']['min_gap_W']>-1.e-8 and after['stats']['unsupported']==0
    save(out/'engage.json',dict(stats,projection=trace,support=after['stats']))
    distance=cv2.resize(x['distance'],(640,480))*5/3
    motion,record=withdraw(cam,engage,distance)
    save(out/'withdraw.json',record)
    def sample(camera,t):
        assert cam is camera
        return motion(t)
    emit(cam,keys,x,out,sample,record,profile=chromatic_scale,unseen=s['state'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[2]=='spoon'
    cv2.setNumThreads(1)
    resolve(Path(sys.argv[1]),Path(sys.argv[3]))
