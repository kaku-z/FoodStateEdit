"""Frictionless geometric seating, coupled camera-space lift, optical controls."""
from prepare_projected_pickup import (read,save,load,sha,setup,store,scene,evidence,render,apply,
                                     polygon,HIST,OUT,KEYS,sys,cv2,np,Image)
from prepare_pickup_light import shade
from prepare_pickup_optics import expose
from foodstateedit.utensils.transfer_path import transfer
from foodstateedit.utensils.continuous_entity import build_continuous_entity
from foodstateedit.video.contour_render import raster_depth_normal


def complete_scene(k):
    s,d=scene(k)
    state=s['state']
    K=state['intrinsics']
    if s['kind']=='spoon':
        model,info=build_continuous_entity(d['rgb'],d['target'],s['model'],state,
            d['old']['material_poses_camera'][-1],volume_from_depth=True,contour_sigma=.28)
        s['model']=model
        assert info['relative_source_load_gap']<1e-8
        y,x=np.mgrid[:288,:384]
        rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K).T
        o,n=state['T_plate'][:3,3],state['T_plate'][:3,2]
        state['after_depth']=np.where(d['target'],(o@n)/(rays@n),state['original_depth'])
        d['cut']=d['target'].copy()
    f=s['model']
    for faces in (f['faces'],f['faces'][f['bottom_faces']]):
        depth,_=raster_depth_normal(f['vertices_source'],faces,K,384,288)
        assert np.array_equal(np.isfinite(depth),d['target']) and np.array_equal(d['target'],d['cut'])
    return s,d


def run_control(dest,k,s,d,tr,fit):
    folder=dest/'conditions'/k
    checks=evidence(s,tr)
    print(k,'fit',fit,flush=True)
    assert checks['min_clearance_W']>.0003
    assert checks['reverse_px']<1e-5 and checks['lift_backslide_W']<1e-5
    assert checks['binding_error']<1e-10 and all(x['ready'] for x in checks['frames'][14:])
    save(folder/'motion.json',checks)
    np.savez_compressed(folder/'model.npz',**s['model'])
    frames,labels,z=render(s,d,tr)
    assert np.array_equal(labels[0]==1,d['target'])
    residual=int((labels[-1,d['target']]>0).sum())
    print('target',int(d['target'].sum()),'still occluded at f32',residual,flush=True)
    assert residual==0
    spec=next(c for c in read(HIST/'frozen/protocol.json')['cases'] if c['id']==k)
    plate=polygon(d['target'].shape,spec['support_polygon'])
    lit,stats=shade(s,d,tr,frames,labels,z,plate,folder)
    optical=load(folder/'optics.npz')
    final,metrics=expose(s,d,tr,lit,dict(z=z,labels=labels),optical['receiver'],range(33))
    store(dest,k,d,tr,final,labels,z,dict(transfer=fit,lighting=stats,response=metrics,source_covered_at_end=residual))


def run(dest):
    setup(dest)
    for k in KEYS:
        s,d=complete_scene(k)
        tr,fit=transfer(**s)
        run_control(dest,k,s,d,tr,fit)
    save(dest/'run_info.json',dict(cases=KEYS,seeds=[11,23],changed='projected handle clearance, wrist turn, spoon obstacle solver and complete pineapple',
        shared='fork and chopsticks capture, receiver and material algorithms, prompt and VACE settings',control='optic'))


if __name__=='__main__':
    assert __debug__
    run(OUT/sys.argv[1])
