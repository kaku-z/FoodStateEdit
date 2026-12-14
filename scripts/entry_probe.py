"""Diagnose a reselected grasp before applying any approach or lift correction."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,read,transfer,camera_model,Obstacles,
                           spring,withdraw,audit_camera,exposures,validate)
from entry_choices import original_match,eligible,approach,MARGIN


def changed_grasp(src,out,*,outside=False):
    keys,x,s,target = prepare(src,'fork',out)
    ref,ref_fit = transfer(**s,check_stroke=True,placements=None)
    before = camera_model(s,dict(target=target),ref,x['photo'],x['support'])
    field = Obstacles(before,s)
    c = original_match(s,ref,ref_fit)
    rows,accepted = eligible(field,s,c,1,outside=outside)
    save(out/'selection.json',dict(margin_W=MARGIN,candidates=len(c),screened=len(rows),
                                   accepted=accepted,attempts=rows))
    assert accepted
    tr,fit = approach(s,c[accepted[0]])
    save(out/'initial.json',fit)
    cam = camera_model(s,dict(target=target),tr,x['photo'],x['support'])
    for k in ('origin','axes','target','K','bg_depth'):
        assert np.array_equal(cam[k],before[k])
    assert cam['W']==before['W']
    assert np.array_equal(cam['target'],x['target'])
    engage,stats = spring(cam,s,out)
    save(out/'engage.json',stats)
    return keys,x,s,cam,engage,field


def probe(src,out):
    keys,x,s,cam,engage,field = changed_grasp(src,out)
    distance = cv2.resize(x['distance'],(640,480))*5/3
    motion,lift = withdraw(cam,engage,distance)
    save(out/'withdraw.json',lift)
    print('joint lift',lift,flush=True)
    poses,binding = validate([motion(i/2.) for i in range(65)],cam)
    field.sweep(motion,np.arange(65)/2.,out/'clearance.json',with_food=True)
    times = np.unique(np.r_[np.arange(9*24+1)/24.,[t for _,_,t in exposures() if t<9.]])
    field.sweep(motion,times,out/'entry.json')
    audit_camera(cam,motion,out/'camera.json')


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isalnum() for arg in sys.argv[1:])
    probe(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'))
