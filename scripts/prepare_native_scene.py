"""Same three selected foods. Rebuild the mesh, grasp, occlusion and receiver together."""
from prepare_transfer_control import complete_scene
from prepare_projected_pickup import (read,save,load,HIST,OUT,KEYS,sys,cv2,np,Image,polygon,evidence)
from prepare_native_pickup import first,init,store_native
from probe_icip_plate_support import refine_whole_footprint
from foodstateedit.utensils.continuous_entity import build_continuous_entity
from foodstateedit.video.contour_render import raster_depth_normal
from foodstateedit.video.native_pickup import camera_model,frame
from foodstateedit.utensils.transfer_path import transfer


def refine(high,seed,donor):
    selected=refine_whole_footprint(high,seed,donor)
    # On the three neutral plates, distinguish illumination from the chromatic
    # direction of the selected piece. Only the uncertain edge can be pruned.
    chrom=high.astype(float)
    chrom/=np.maximum(chrom.sum(-1,keepdims=True),1.)
    observed=np.median(chrom[donor],axis=0)
    inside=cv2.distanceTransform(selected.astype('uint8'),cv2.DIST_L2,5)
    true_food=np.median(chrom[inside>5],axis=0)
    axis=true_food-observed
    assert np.linalg.norm(axis)>.09
    a=(chrom-observed)@axis/(axis@axis)
    keep=selected&((inside>3.2)|(a>.24))
    count,groups=cv2.connectedComponents(keep.astype('uint8'))
    core=np.unique(groups[inside>5])
    assert len(core)==1 and core[0]!=0
    mask=groups==core[0]
    assert not (mask&donor).any() and .70<(seed&mask).sum()/(seed|mask).sum()<=1.
    print('edges',int(seed.sum()),int(mask.sum()),'components',count-1,'dropped',int((keep&~mask).sum()),flush=True)
    return mask


def native_scene(k):
    s,d=complete_scene(k)
    state=s['state']
    K=np.diag([5/3,5/3,1.])@state['intrinsics']
    src=first(k)
    old=s['model']
    seed=np.isfinite(raster_depth_normal(old['vertices_source'],old['faces'],K,640,480)[0])
    spec=next(c for c in read(HIST/'frozen/protocol.json')['cases'] if c['id']==k)
    donors=polygon(d['target'].shape,spec['support_polygon'])
    plate=cv2.resize(donors.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    selected=refine(src,seed,plate)
    high_state=dict(state,intrinsics=K,original_depth=cv2.resize(state['original_depth'],(640,480),interpolation=cv2.INTER_LINEAR))
    obj,info=build_continuous_entity(src,selected,old,high_state,d['old']['material_poses_camera'][-1],
                                    volume_from_depth=True,contour_sigma=.28)
    for faces in (obj['faces'],obj['faces'][obj['bottom_faces']]):
        rendered=np.isfinite(raster_depth_normal(obj['vertices_source'],faces,K,640,480)[0])
        assert np.array_equal(rendered,selected),(k,int(np.sum(rendered!=selected)))
    assert info['relative_source_load_gap']<1e-8
    target=np.isfinite(raster_depth_normal(obj['vertices_source'],obj['faces'][obj['bottom_faces']],state['intrinsics'],384,288)[0])
    o,n=state['T_plate'][:3,3],state['T_plate'][:3,2]
    y,x=np.mgrid[:288,:384]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(state['intrinsics']).T
    state['after_depth']=np.where(target,(o@n)/(rays@n),state['original_depth'])
    d['cut']=d['target']=target
    s['model']=obj
    info.update(native_area=int(selected.sum()),initial_area=int(seed.sum()),removed=int((seed&~selected).sum()),
                added=int((selected&~seed).sum()),target_iou=float((selected&seed).sum()/(selected|seed).sum()))
    return s,d,donors,src,seed,selected,info

def run(dest,count,exposure):
    assert count in (33,65)
    fps=12*((count-1)//32)
    init(dest,count,fps,'native camera rays and contact')
    for k in KEYS:
        s,d,donors,src,seed,selected,info=native_scene(k)
        tr,fit=transfer(**s)
        checks=evidence(s,tr)
        assert checks['binding_error']<1e-10 and checks['min_clearance_W']>.0003
        assert all(v['ready'] for v in checks['frames'][14:])
        assert checks['reverse_px']<1e-5 and checks['lift_backslide_W']<1e-5
        cam=camera_model(s,d,tr,src,donors)
        assert np.array_equal(cam['target'],selected)
        labels=[];images=[]
        for t in np.linspace(0,32,count):
            im,lab=frame(cam,t,exposure)
            if t==0:
                assert not np.any(lab==2)
                im=src.copy()
            labels.append(lab)
            images.append(im)
        labels=np.stack(labels)
        clip=np.stack(images)
        assert (labels[(count-1)//2:]==1).any((1,2)).all()
        assert (labels[(count-1)//2:]==2).any((1,2)).all()
        assert not np.any(labels[-1,selected])
        print('aperture',exposure,'clearance',checks['min_clearance_W'],'bind',checks['bind'],flush=True)
        store_native(dest,k,clip,dict(mesh=info,transfer=fit,shutter_half_in_12fps_samples=exposure))
        p=dest/'conditions'/k
        np.savez_compressed(p/'layers.npz',labels=labels,target=selected,old_target=seed,receiver=cam['region'])
        np.savez_compressed(p/'trajectory.npz',**tr)
        np.savez_compressed(p/'model.npz',**s['model'])
        save(p/'motion.json',checks)
        save(p/'contact_prior_pose.json',evidence(s,load(OUT/'transfer/conditions'/k/'trajectory.npz'))['bind'])
        Image.fromarray(cam['clean'].round().astype('uint8')).save(p/'receiver.png')


if __name__=='__main__':
    assert __debug__
    run(OUT/sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
