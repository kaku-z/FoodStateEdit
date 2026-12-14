"""One pre-decoder intervention on the moving load, paired with coupled1."""
import json
from shutil import copyfile
from ablation_flat_geometry import (np,cv2,T,read,load,save,sha,Path,stage,fit,transport,motion_state,
                                     masks,apply,sha256,BASE,OUT)
from ablation_flat_depth import optical,optical_sheet,optical_matrix
from coupled_pickup import (forged_fork,spoon_shell,select_path,project_rate,calibrate,chromatic_scale,
                            foreground,finish,complete_surfaces,complete_ambient,frame,Image)
from foodstateedit.video.native_pickup import layer,receiver,food_radiance
from foodstateedit.video.pickup_radiance import ray_tree
from foodstateedit.video.contour_render import raster_depth_normal

ACTIVE = list(range(29,65))
SAMPLES = {i:([0,-1,1] if i<63 else [0]) for i in ACTIVE}
assert len(ACTIVE)==36 and sum(map(len,SAMPLES.values()))==104


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def setup(job,rec,x,s,cam,m):
    mesh = motion_state(m,28)[0]
    kind = rec['tool']
    if kind in ('fork','spoon'):
        body,normals = forged_fork(cam['W'],s['fork_tips']) if kind=='fork' else spoon_shell(cam['W'])
        assert np.array_equal(body['faces'],mesh['faces']) and np.allclose(body['vertices'],mesh['vertices'])
        cam.update(mesh=body,tool_normals=normals)
    else:
        assert kind=='chopsticks'
    base,parent = Path(job['base']),Path(job['carry'])
    path,knots = select_path(cam,base,job['path_type'])
    theta = np.array(read(parent/'orientation.json')['theta'])
    phase,schedule = project_rate(cam,path,knots,theta,np.array(read(T/'beat3/clock.json')['d']))
    assert abs(schedule['eta']-rec['time_eta'])<1.e-8
    def pose(camera,t):
        assert camera is cam and 14.<=t<=32.
        P,M,_ = path(phase(min(1.,(t-14.)/18.)),theta)
        return mesh,P[0],M[0]
    plate = cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    finish(cam,rgb=True)
    complete_surfaces(cam,s['state'])
    old = cam['clean']
    new,stats,_ = complete_ambient(cam,s['state'],plate)
    assert np.array_equal(old[~cam['target']],new[~cam['target']])
    assert json.loads(json.dumps(stats,allow_nan=False))==rec['receiver']
    return pose,old,new


def integrate(cam,pose,old,new,i,display):
    # Match native_pickup.frame with only the moving surface replaced. Read
    # visibility from the center pose before selecting the receiver estimate.
    t = i/2.
    mesh,P,M = pose(cam,t)
    layers = []
    def sample(j,p,a):
        rgba,labels = display(mesh,p,a)
        layers.append(j)
        return rgba,labels
    rgba,labels = sample(0,P,M)
    opened = cam['target']&(labels==0)
    cam['clean'] = np.where(opened[...,None],new,old)
    bg = receiver(cam,mesh,P,M)
    if t<31.5:
        rgba *= 4/9
        for dt in (-1,1):
            body,p,a = pose(cam,t+dt*.12*np.sqrt(.6))
            assert body is mesh
            rgba += (5/18)*sample(dt,p,a)[0]
    assert layers==SAMPLES[i]
    alpha = rgba[...,3:]
    assert alpha.max()<=1.00001 and alpha.min()>=0 and np.isfinite(rgba).all()
    linear = rgba[...,:3]+(1-alpha)*(bg/255)**2.2
    result = np.clip(255*np.clip(linear,0,1)**(1/2.2)+.5,0,255).astype('uint8')
    return cam['rest'](cam,mesh,P,M,labels,result),labels,layers


def display_plane(cam,plane,rho):
    # The optical scale is a z-buffer convention only. Cast shadows, metal
    # reflections and contact illumination all use the same unscaled plane.
    cam.update(food=plane,ray_tree=ray_tree(plane))
    sheet = optical_sheet(plane,rho)
    def display(mesh,P,M):
        G = optical_matrix(M,rho)
        def shade_food(cc,p,g,tool,points,normals,observed):
            assert tool is mesh and p is P and g is G and observed.all()
            return food_radiance(cam,P,M,mesh,points/rho,normals,observed,cam['incoming'])
        def shade_tool(cc,p,g,points,normals):
            assert p is P and g is G
            return cam['shade_tool'](cam,P,M,points,normals)
        optical_camera = dict(cam,food=sheet,shade_food=shade_food,shade_tool=shade_tool)
        return layer(optical_camera,mesh,P,G,2,cam['psf'])
    return display


def partitions(cam,tool,P):
    if cam['kind']!='chopsticks':
        return None
    # The mesh merges the minus-y stick and the plus-y stick in that order.
    v,f = tool['vertices'],tool['faces']
    n = len(v)//2
    assert 2*n==len(v) and v[:n,1].mean()<0<v[n:,1].mean()
    assert np.all((f<n).all(1)|(f>=n).all(1))
    K = np.diag([2.,2.,1.])@cam['K']
    w = apply(P,v)
    z = np.stack([raster_depth_normal(w,f[(f[:,0]<n)==b],K,1280,960)[0] for b in (True,False)])
    parts = np.where(np.isfinite(z).any(0),1+np.argmin(z,axis=0),0)
    return cv2.resize(parts.astype(np.uint8),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)


def visible(label,mask,parts):
    # Visible contacts count food pixels sharing an edge with the visible tool.
    food = label==1
    tool = label==2
    assert food.any() and tool.any()
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    def touch(active):
        return int(np.count_nonzero(food & (cv2.dilate(active.astype(np.uint8),cross)>0)))
    counts = [touch(tool)]
    if parts is not None:
        assert np.all(parts[tool]>0)
        counts.extend(touch(tool&(parts==j)) for j in (1,2))
    return dict(food=int(food.sum()),tool=int(tool.sum()),touch=counts,
                center_yx=np.argwhere(food).mean(0).tolist(),exposed=int((mask&(label==0)).sum()))


def compare(i,cam,tool,P,a,b,rgb,baseline,previous,previous_baseline,layers):
    masks = cam['target']
    parts = partitions(cam,tool,P)
    va,vb = visible(a,masks,parts),visible(b,masks,parts)
    assert rgb.dtype==baseline.dtype==a.dtype==b.dtype==np.uint8
    diff = abs(rgb.astype(np.int16)-baseline)
    delta = float(diff.mean())
    if not np.isfinite(delta) or delta<=0.:
        raise RuntimeError(f'no finite active change at frame {i}')
    # A paired f28-to-f29 discontinuity measure over the union of visible loads.
    support = (a==1)|(b==1)
    def step(first,last):
        return float(abs(last[support].astype(np.int16)-first[support]).mean())
    return dict(frame=i,layers=layers,delta_l1=delta,changed=int(diff.any(2).sum()),solid=va,flat=vb,
        area_ratio=vb['food']/va['food'],step_solid_l1=step(previous_baseline,baseline),step_flat_l1=step(previous,rgb),
        visible_center_shift=float(np.linalg.norm(np.array(va['center_yx'])-np.array(vb['center_yx']))),
        xor_food=int(((a==1)^(b==1)).sum()),xor_tool=int(((a==2)^(b==2)).sum()),
        xor_exposed=int((masks&((a==0)^(b==0))).sum()))


def render(job,dest,freeze):
    key = job['key']
    rec,x,s,cam,m,rgb,labels = stage(job,dest)
    print(key,'source checked',flush=True)
    mask = cam['target']
    plane,q,C,raw,flat,info = fit(cam,'center')
    H,test = transport(cam,m,plane,q,C,raw,flat)
    rho,order = optical(cam,m,plane,q,C,raw,flat)
    assert max(test['center_drift_px'])<1.e-7 and test['min_facing_cos']>0
    assert min(test[k] for k in ('min_determinant','minimum_depth','min_clearance_W'))>0
    pilot = read(OUT/'probe2'/key/'geometry.json')
    model = dict(key=key,**info,**test,optical=order)
    assert model=={k:v for k,v in pilot.items() if k!='labels'}
    save(dest/'geometry.json',model)
    np.savez_compressed(dest/'plane.npz',**plane,q=q,anchor=C,homographies=H,frames=np.arange(28,65),
                        depth_scale=rho,K=cam['K'],mask=mask)
    pose,old,new = setup(job,rec,x,s,cam,m)
    def native(body,P,M):
        return layer(cam,body,P,M,2,cam['psf'])
    for i in (38,59):
        cam['clean'] = np.where((mask&(labels[i]==0))[...,None],new,old)
        replay,seg = frame(cam,i/2.,.12,pose_at=pose)
        assert np.array_equal(replay,rgb[i]) and np.array_equal(seg,labels[i]),(i,key)
        actual,seg,_ = integrate(cam,pose,old,new,i,native)
        assert np.array_equal(actual,rgb[i]) and np.array_equal(seg,labels[i]),(i,key,'integration')
    print(key,'replayed native and paired integrations',flush=True)
    tool = motion_state(m,28)[0]
    display = display_plane(cam,plane,rho)
    clip = rgb.copy()
    seg = labels.copy()
    rows = []
    for i in ACTIVE:
        _,p,a = pose(cam,i/2.)
        assert np.max(abs(p-m['poses_camera'][i]))<1.e-8 and np.max(abs(a-m['material_poses_camera'][i]))<1.e-8
        clip[i],seg[i],layers = integrate(cam,pose,old,new,i,display)
        row = compare(i,cam,tool,p,labels[i],seg[i],clip[i],rgb[i],clip[i-1],rgb[i-1],layers)
        rows.append(row)
        print(key,'planar-control',i,'layers',layers,'pixels',row['changed'],'delta_l1',row['delta_l1'],flush=True)
        if i in (29,38,59,64):
            check = pilot['labels'][str(i)]
            assert all(row[k]==check[k] for k in ('xor_food','xor_tool','area_ratio')),(key,i)
            screen,_ = masks(cam,optical_sheet(plane,rho),tool,p,optical_matrix(a,rho))
            assert np.array_equal(screen,seg[i])
    assert [r['frame'] for r in rows]==ACTIVE and [r['layers'] for r in rows]==list(SAMPLES.values())
    assert np.array_equal(clip[:29],rgb[:29]) and np.array_equal(seg[:29],labels[:29])
    assert np.all(seg[-1,mask]==0) and np.isin(seg,[0,1,2]).all()
    diff = abs(clip.astype(np.int16)-rgb)
    changed = diff.any(3)
    assert np.all(changed[29:].any((1,2))) and not changed[:29].any()
    assert diff.mean()>0 and np.isfinite(diff.mean())
    assert np.allclose([row['delta_l1'] for row in rows],diff.mean((1,2,3))[29:],rtol=0,atol=0)
    print(key,'frames/layers',len(rows),sum(len(r['layers']) for r in rows),
          'full delta_l1',diff.mean(),'changed delta_l1',diff[changed].mean(),flush=True)
    save(dest/'comparison.json',rows)
    np.savez_compressed(dest/'control.npz',xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=seg)
    disk = load(dest/'control.npz')
    assert disk['xor'].dtype==disk['labels'].dtype==np.uint8
    assert np.array_equal(np.bitwise_xor.accumulate(disk['xor'],axis=0),clip) and np.array_equal(disk['labels'],seg)
    copyfile(Path(job['carry'])/'motion.npz',dest/'motion.npz')
    assert sha(dest/'motion.npz')==rec['pose_sha256']
    frames = [28,29,45,64]
    Image.fromarray(np.vstack([np.hstack(list(q[frames])) for q in (rgb,clip)])).save(dest/'paired.png')
    completed = dict(request=rec['request'],tool=rec['tool'],parent=job,baseline=str(BASE/key),
        control_sha256=sha(dest/'control.npz'),prior_sha256=rec['control_sha256'],
        pose_sha256=sha(dest/'motion.npz'),plane_sha256=sha(dest/'plane.npz'),freeze_sha256=freeze,
        source_photo_u8_sha256=digest(x['photo']),source_mask_bool_sha256=digest(mask),
        relative_volume_error=rec['relative_volume_error'],binding=rec['binding'],
        volume_scope='Binding and relative volume error refer only to the archived 3D motion donor.',
        display_load='single homography, no volume or side faces',display_volume=None,display_support_certified=False,
        orientation=rec['orientation'],time_eta=rec['time_eta'],rotation_eta=rec['rotation_eta'],
        maxima=rec['maxima'],mean_delta_l1=float(diff.mean()),active_delta_l1=float(diff[changed].mean()),
        receiver=rec['receiver'],original_pixels=int(mask.sum()),exposed=(mask&(seg==0)).sum((1,2)).tolist(),
        changed=changed.sum((1,2)).tolist(),planned_frames=ACTIVE,executed_frames=[r['frame'] for r in rows],
        planned_layers=sum(map(len,SAMPLES.values())),executed_layers=sum(len(r['layers']) for r in rows),
        exact_rgb_label_prefix=[0,28],replayed_coupled_frames=[38,59])
    save(dest/'complete.json',completed)
    return completed

