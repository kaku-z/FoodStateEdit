"""Compare a completed development control with the matching frozen grid1 control."""
from pathlib import Path
from pinch_approach import argparse,DATA,OUT,np,cv2,sha,read,save,H,MU,BUDGET
from foodstateedit.utensils.apparent_contact import tolerance
from foodstateedit.utensils.natural_motion import apply,project
from foodstateedit.utensils.swept_pinch import axes
from com_margin import saved


def measure(src,folder):
    cert = saved(src,folder,budget=BUDGET,h=H,mu=MU)
    meta = read(folder/'complete.json')
    assert meta['control_sha256']==sha(folder/'control.npz') and meta['tool']=='chopsticks'
    assert meta['relative_volume_error']<1.e-8 and meta['mean_delta_l1']>0.
    with np.load(src/'scene.npz') as x,np.load(src/'surface.npz') as s:
        cam = dict(kind='chopsticks',W=float(x['W']),K=np.diag([5/3,5/3,1.])@x['K'],
                   food=dict(vertices_source=s['vertices_source'],faces=s['faces']))
        photo = x['photo']
    with np.load(folder/'control.npz') as ctrl:
        video = np.bitwise_xor.accumulate(ctrl['xor'],axis=0)
        labels = ctrl['labels']
    assert video.dtype==np.uint8 and video.shape==(65,480,640,3) and np.array_equal(video[0],photo)
    assert labels.dtype==np.uint8 and labels.shape==(65,480,640)
    with np.load(folder/'motion.npz') as m:
        tool = dict(vertices=m['tool_vertices'][30],faces=m['tool_faces'])
        states = [(tool,P,M) for P,M in zip(m['poses_camera'][30:],m['material_poses_camera'][30:],strict=True)]
    assert len(states)==35
    projection = tolerance(cam,states)
    margin,length = np.array(projection['clearance_px']),np.array(projection['length'])
    assert margin.shape==length.shape==(35,2)
    # Separate visibility in the saved raster. Count visible pixels of each
    # tool adjacent to the food label, only within two diameters of the tip.
    tips = axes(tool,cam['W'])[:,0]*cam['W']
    y,x = np.mgrid[:480,:640]
    xy = np.stack([x+.5,y+.5],axis=2)
    contacts = []
    for label,(_,P,M) in zip(labels[30:],states,strict=True):
        world = apply(P,tips)
        xy0 = project(world,cam['K'])
        radius = .036*cam['W']*cam['K'][0,0]/world[:,2]
        assert np.linalg.norm(xy0[1]-xy0[0])>radius.sum()
        edge = (cv2.dilate((label==1).astype('uint8'),np.ones((3,3),np.uint8))!=0)&(label==2)
        distances = np.linalg.norm(xy[edge,None,:]-xy0,axis=-1)
        contacts.append((distances<=radius).sum(0))
    touches = np.array(contacts)
    report = dict(folder=folder.relative_to(DATA).as_posix(),control_sha256=meta['control_sha256'],
          motion_sha256=cert['motion_sha256'],min_beta=min(f['beta'] for f in cert['frames']),
          peak_required_normal_mg=cert['peak_required_normal_mg'],infeasible=cert['infeasible'],
          radius_W=cert['radius_W'],worst_frame=cert['worst_frame'],input_sha256=cert['input_sha256'],
          contact_samples=cert['contact_samples'],min_length_diameters=float(length.min()),
          mean_shorter_diameters=float(length.min(1).mean()),min_clearance_px=float(margin.min()),
          mean_weaker_clearance_px=float(margin.min(1).mean()),
          both_adjacent_frames=int((touches.min(1)>0).sum()),min_adjacent_px=int(touches.min()),
          mean_smaller_adjacent_px=float(touches.min(1).mean()),rendered_adjacent_pixels=touches.tolist(),
          projection=projection)
    return video,report


def compare(scene,tag,output):
    assert scene=='potato' and tag.isidentifier() and output.isidentifier()
    src = DATA/'cross/inputs'/scene
    key = scene+'_chopsticks'
    plan = OUT/tag/key
    target = OUT/output/key
    target.mkdir(parents=True)
    verified = read(plan/'verified.json')
    assert all(sha(plan/f)==h for f,h in verified['hashes'].items())
    old,before = measure(src,DATA/'grid1'/key)
    new,after = measure(src,plan)
    assert np.array_equal(new[0],old[0])
    assert after['peak_required_normal_mg']==verified['peak_required_normal_mg']
    assert after['input_sha256']==before['input_sha256']
    delta = np.abs(new.astype(np.int16)-old)
    per_frame = delta.mean((1,2,3))
    assert delta.shape==(65,480,640,3) and np.isfinite(per_frame).all()
    assert per_frame[0]==0 and delta.mean()>0. and per_frame[30:].min()>0.
    record = dict(control_frames=65,frame0_equal=True,mean_delta_l1=float(delta.mean()),
         frame_delta_l1=per_frame.tolist(),transfer_delta_l1=float(delta[30:].mean()),
         changed_rgb_pixels=int(np.any(delta>0,axis=-1).sum()),before=before,after=after,
         code_sha256=sha(Path(__file__)))
    save(target/'comparison.json',record)
    print('mean_delta_l1',record['mean_delta_l1'],'frame0 equal',record['frame0_equal'],
          'transfer_delta_l1',record['transfer_delta_l1'])
    for field in ('min_beta','peak_required_normal_mg','radius_W','min_length_diameters',
                  'mean_shorter_diameters','min_clearance_px','mean_weaker_clearance_px',
                  'both_adjacent_frames','min_adjacent_px','mean_smaller_adjacent_px'):
        print(field,before[field],after[field])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato',))
    p.add_argument('tag')
    p.add_argument('output')
    args = p.parse_args()
    compare(args.scene,args.tag,args.output)
