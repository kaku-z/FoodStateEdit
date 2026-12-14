"""Compare projected photo-face area, silhouette widths and bilateral attachment over f30-f64."""
from pinch_floor import (np,cv2,read,save,sha,prepare,OLD,OUT,DATA,centers,footprint,apply,
                         project,raster_depth_normal,argparse)
from foodstateedit.utensils.apparent_contact import tolerance


def moment_width(mask):
    y,x = np.nonzero(mask)
    assert len(x)>32
    z = np.c_[x,y].astype(float)
    z -= z.mean(0)
    size = np.sqrt(np.linalg.eigvalsh(z.T@z/len(z)))
    assert size[0]>0.
    return size


def visual(d,M,tool,P):
    food,K = d.cam['food'],d.K
    world = apply(M,food['vertices_source'])
    face,seen = food['faces'],food['observed_faces']
    obs = raster_depth_normal(world,face[seen],K,640,480)[0]
    rest = raster_depth_normal(world,face[~seen],K,640,480)[0]
    if tool is None:
        assert P is None and np.array_equal(M,np.eye(4))
        rods = np.full_like(obs,np.inf)
    else:
        rods = raster_depth_normal(apply(P,tool['vertices']),tool['faces'],K,640,480)[0]
    z = float(apply(M,d.center)[2])
    assert z>0.
    shown = (obs<=rest)&(obs<rods)
    full = np.isfinite(np.minimum(obs,rest))
    visible = np.minimum(obs,rest)<rods
    w = moment_width(full)
    return np.array([shown.sum()*z*z,full.sum()*z*z,w[0]*z,w[0]/w[1],
                     shown.sum()/full.sum(),visible.sum()/full.sum()])


def metric(d,states):
    assert len(states)==35
    base = visual(d,np.eye(4),None,None)
    shape = np.array([visual(d,m,tool,p) for tool,p,m in states])
    shape[:,:4] /= base[:4]
    raw = tolerance(d.cam,states)
    assert raw['minimum']>0.
    centres = centers(d,states[0])
    gap,area = [np.array(y) for y in zip(*(footprint(d,s,centres) for s in states),strict=True)]
    assert np.array_equal(gap,np.array(raw['clearance_px']))
    length = np.array(raw['length'])
    assert gap.shape==length.shape==(35,2) and area.shape==(35,2,13)
    minimum = gap.min(1)
    def summary(i):
        ok = minimum[i]>0.
        return dict(frames=len(ok),bilateral_positive=int(ok.sum()),
          min_margin=float(minimum[i].min()),lower_quartile=float(np.quantile(minimum[i],.25)),
          weak_avg=float(minimum[i].mean()),side_mean=gap[i].mean(0).tolist(),
          side_positive=(gap[i]>0.).sum(0).tolist(),
          weaker_min_length=float(length[i].min()),weaker_mean_length=float(length[i].min(1).mean()),
          min_photo_area=float(shape[i,0].min()),min_silhouette_width=float(shape[i,2].min()),
          min_silhouette_aspect=float(shape[i,3].min()))
    return dict(all=summary(slice(None)),initial=summary(slice(0,18)),transition=summary(slice(15,19)),
                terminal=summary(slice(24,35)),visible_contact=raw,area_px2=area[:,:,:3].tolist(),
                surface_fields=['photo_visible_area_norm','silhouette_area_norm','silhouette_width_norm',
                    'silhouette_aspect_norm','photo_visible_frac','food_visible_frac'],
                surface=shape.tolist())


def reference_paths(group,case):
    if group=='force':
        base = DATA/'force_grip'
        manifest = read(base/'release/manifest.json')
        assert case in manifest['accepted']
        row = manifest['cases'][case]
        assert row['status']=='accepted' and row['plan']=='motion_b/'+case
        folder = base/row['plan']
        assert row['archive_sha256']==sha(folder/'motion.npz')
        assert row['control_sha256']==sha(folder/'control.npz')
        return {'force_motion_b':folder}
    assert group=='approach'
    return {name:OLD/name/case for name in ('motion_b','motion_c')}


def saved_states(folder,keys,group='approach'):
    assert read(folder/'request.json')['input_sha256']==keys
    info = read(folder/'complete.json')
    assert info['control_sha256']==sha(folder/'control.npz') and info['request']==keys
    assert info['relative_volume_error']<1.e-8 and info['mean_delta_l1']>0.
    cert = read(folder/'com_margin.json')
    assert cert['input_sha256']==keys and cert['motion_sha256']==sha(folder/'motion.npz')
    if group=='force':
        assert folder==reference_paths(group,folder.name)['force_motion_b']
    else:
        assert group=='approach'
        audit = read(folder/'verified.json')
        assert audit['hashes']['motion.npz']==sha(folder/'motion.npz')
    with np.load(folder/'motion.npz') as a:
        mesh = dict(vertices=a['tool_vertices'][30],faces=a['tool_faces'])
        assert np.array_equal(a['load_attached'],np.arange(65)>=30)
        return [(mesh,p,m) for p,m in zip(a['poses_camera'][30:],a['material_poses_camera'][30:],strict=True)]


def baseline(args):
    folder,keys,x,d,distance = prepare(args.scene,args.tag,vars(args))
    data = {}
    for parent in args.source:
        assert parent.isidentifier()
        location = reference_paths(args.reference,folder.name)[parent]
        states = saved_states(location,keys,args.reference)
        info = metric(d,states)
        info.update(motion_sha256=sha(location/'motion.npz'),control_sha256=sha(location/'control.npz'))
        print(parent,info['all'],info['initial'],info['terminal'])
        print('surface',np.round(info['surface'],3)[::3])
        print('contact area',np.round(np.array(info['area_px2'])[:,:,:2],2)[::3])
        data[parent] = info
    save(folder/'baseline.json',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source',nargs='+')
    p.add_argument('--reference',choices=('approach','force'),default='approach')
    baseline(p.parse_args())
