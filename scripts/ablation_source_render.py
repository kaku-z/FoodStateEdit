"""Replay coupled1 exactly. Intervene only on the static receiver before the native optical composite."""
from ablation_source_run import (ARMS, DEST, T, REF, ROOT, Path, sys, os, save, read, sha, verify, stamp)
import hashlib
if not __debug__:
    raise RuntimeError('Python assertions required')
sys.dont_write_bytecode=True
for prefix in ('OMP','OPENBLAS','BLIS','MKL','NUMEXPR','NUMBA'):
    os.environ[prefix+'_NUM_THREADS']='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
cache=('\\\\?\\' if os.name=='nt' else '')+str(DEST/'cache')
os.environ['NUMBA_CACHE_DIR']=cache
import numba
from threadpoolctl import threadpool_info
from coupled_pickup import (np, cv2, prepare, load, Image, calibrated_scene, motion_state, forged_fork,
     spoon_shell, select_path, project_rate, calibrate, chromatic_scale, foreground, finish, complete_surfaces,
     complete_ambient, frame)
from bed_receiver import complete_receiver
from foodstateedit.video.native_pickup import layer, receiver
from foodstateedit.video.pickup_finish import polished
from foodstateedit.video.pickup_unseen import material
from foodstateedit.video.pickup_radiance import photo_weight
# Project imports set historic cache locations. Override before any native compilation.
os.environ['NUMBA_CACHE_DIR']=cache
numba.config.reload_config()
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert numba.config.CACHE_DIR==cache and numba.get_num_threads()==cv2.getNumThreads()==1
assert not cv2.ocl.useOpenCL() and all(r['num_threads']==1 for r in threadpool_info())
N=65
HW=(480,640)
SHAPE=(N,*HW,3)
SAMPLES=(36,48,64)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def control(folder,digest,source):
    assert sha(folder/'control.npz')==read(folder/'complete.json')['control_sha256']==digest
    data=load(folder/'control.npz')
    assert set(data)=={'xor','labels'}
    x,m=data['xor'],data['labels']
    assert x.shape==SHAPE and m.shape==SHAPE[:-1] and x.dtype==m.dtype==np.uint8
    assert np.array_equal(x[0],source['photo']) and np.array_equal(m[0],source['target'])
    assert m.max()==2 and not m[-1,source['target']].any()
    assert all((m[28:]==v).any((1,2)).all() for v in (1,2))
    np.bitwise_xor.accumulate(x,axis=0,out=x)
    return x,m


def initialize(row,folder):
    job=row['job']
    key=job['key']
    src,base,ref,parent=map(Path,[job[k] for k in ('src','base','reference','carry')])
    prior=read(parent/'complete.json')
    full=read(REF/key/'complete.json')
    orient=read(parent/'orientation.json')
    assert row['control']==full['control_sha256'] and row['carry']==full['prior_sha256']==prior['control_sha256']
    assert row['motion']==orient['new_sha256']==sha(parent/'motion.npz')==full['pose_sha256']
    assert row['orientation']==sha(parent/'orientation.json') and orient['old_sha256']==sha(ref/'motion.npz')
    assert prior['binding']==full['binding'] and full['binding']['bind_frame']==28
    assert prior['relative_volume_error']==full['relative_volume_error']<1.e-8
    kind=prior['tool']
    if kind in ('chopsticks','spoon'):
        assert read(parent/'after_force.json')['peak_required_normal_mg']<=5.
    keys,x,s,target=prepare(src,kind,folder)
    assert full['parent']==job and full['tool']==kind and row['request']==keys==prior['request']==full['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    m=load(parent/'motion.npz')
    tool=motion_state(m,28)[0]
    if kind in ('fork','spoon'):
        body,normals=forged_fork(cam['W'],s['fork_tips']) if kind=='fork' else spoon_shell(cam['W'])
        assert np.array_equal(body['faces'],tool['faces']) and np.allclose(body['vertices'],tool['vertices'])
        cam.update(mesh=body,tool_normals=normals)
    else:
        assert kind=='chopsticks'
    path,knots=select_path(cam,base,job['path_type'])
    theta=np.array(orient['theta'])
    phase,schedule=project_rate(cam,path,knots,theta,np.array(read(T/'beat3/clock.json')['d']))
    assert abs(schedule['eta']-read(parent/'continuous.json')['eta'])<1.e-8
    assert schedule['eta']==full['time_eta'] and schedule['maxima']==full['maxima']
    def pose(camera,t):
        assert camera is cam and t>=14.
        P,M,_=path(phase(min(1.,(t-14.)/18.)),theta)
        return tool,P[0],M[0]
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    finish(cam,rgb=True)
    complete_surfaces(cam,s['state'])
    assert cam['shade_tool'] is polished and cam['shade_food'] is material and cam['rest'] is photo_weight
    mask=cam['target']
    assert np.array_equal(mask,x['target']) and np.all(cam['old_edge'][mask]==1.)
    old=cam['clean']
    photo=x['photo'].astype(np.float32)
    unchanged={k:digest(cam[k]) for k in ('world','high','texture','clean','old_edge','old_visibility','lights','recv')}
    new,stats,_=complete_ambient(cam,s['state'],plate)
    bed,prior_stats=complete_receiver(cam,s['state'],plate)
    assert full['receiver']==stats and prior_stats==stats['prior']
    assert all(v.dtype==np.float32 and v.shape==(*HW,3) and np.isfinite(v).all() for v in (new,old,bed,photo))
    assert np.array_equal(old[~mask],new[~mask]) and np.array_equal(old[~mask],bed[~mask])
    assert all(digest(cam[k])==h for k,h in unchanged.items())
    gate=stats['reliability']['information_gain']
    assert gate==row['gain'] and ((gate==0.)==np.array_equal(new,bed))
    static=dict(gain=gate,angular_inactive=gate==0.,full_sha256=digest(new),old_sha256=digest(old),
         bed_sha256=digest(bed),photo_sha256=digest(photo),actual_old_l1=float(abs(new[mask]-old[mask]).mean()),
         actual_bed_l1=float(abs(new[mask]-bed[mask]).mean()),actual_photo_l1=float(abs(new[mask]-photo[mask]).mean()),
         render_inputs=unchanged)
    assert static['actual_old_l1']==stats['delta_l1'] and static['actual_bed_l1']==stats['reliability']['write_delta_l1']
    assert static['actual_photo_l1']>0
    save(folder/'receiver.json',static)
    print('receiver',static,flush=True)
    carried,labels=control(parent,row['carry'],x)
    expected,other=control(REF/key,row['control'],x)
    assert np.array_equal(labels,other) and np.array_equal(expected[:29],carried[:29])
    assert np.array_equal(labels[0],mask)
    return cam,pose,m,old,new,photo,expected,carried,labels,full,static


def exposure(cam,pose,m,i):
    """The native shutter integration, reused without change in all three branches."""
    t=i/2.
    mesh,P,M=pose(cam,t)
    err=max(float(abs(P-m['poses_camera'][i]).max()),float(abs(M-m['material_poses_camera'][i]).max()))
    assert err<1.e-8
    times=[t]
    matrices=[P,M]
    rgba,lab=layer(cam,mesh,P,M,2,cam['psf'])
    if t<31.5:
        rgba*=4/9
        for sign in (-1,1):
            time=t+sign*.12*np.sqrt(.6)
            other,p,a=pose(cam,time)
            assert other is mesh
            rgba+=(5/18)*layer(cam,mesh,p,a,2,cam['psf'])[0]
            times.append(float(time))
            matrices.extend([p,a])
    assert rgba.dtype==np.float32 and rgba.shape==(*HW,4) and np.isfinite(rgba).all()
    assert rgba[...,3].max()<=1.00001 and rgba[...,3].min()>=0.
    info=dict(times12=times,pose_error=err,poses_sha256=digest(np.stack(matrices)),rgba_sha256=digest(rgba))
    return (mesh,P,M),rgba,lab,info


def view(cam,position,rgba,lab,clean):
    """Use the original shadow function and native gamma, rounding and resting-image rule."""
    cam['clean']=clean
    bg=receiver(cam,*position)
    alpha=rgba[...,3:]
    linear=rgba[...,:3]+(1-alpha)*(bg/255)**2.2
    sensor=255*np.clip(linear,0,1)**(1/2.2)
    result=np.clip(sensor+.5,0,255).astype('uint8')
    rendered=cam['rest'](cam,*position,lab,result)
    assert bg.dtype==linear.dtype==sensor.dtype==np.float32 and rendered.dtype==np.uint8
    assert np.isfinite(sensor).all()
    return rendered,bg,sensor


def compare(i,mask,lab,opened,source,condition,old,new):
    reference,bg,sensor=old
    rgb,alternate,exposure=new
    clean=np.any(source!=condition,axis=2)
    background=np.any(bg!=alternate,axis=2)
    continuous=np.any(sensor!=exposure,axis=2)
    diff=abs(rgb.astype(np.int16)-reference)
    changed=diff.any(2)
    assert not (clean&~opened).any() and not (background&~clean).any()
    assert not (continuous&~background).any() and not (changed&~continuous).any()
    assert not (changed&(lab!=0)).any() and not (changed&~mask).any()
    counts=[int(m.sum()) for m in (opened,clean,background,continuous,changed)]
    reason=None
    if counts[-1]==0:
        reason=('inherited_f0_f28' if i<29 else 'no_visible_target' if not counts[0] else
                'identical_clean_on_visible_support' if not counts[1] else 'identical_shaded_receiver' if not counts[2] else
                'no_sensor_response' if not counts[3] else 'rounded_to_same_uint8')
    value=float(diff.mean())
    assert np.isfinite(value) and (value>0)==(reason is None)
    return dict(frame=i,allowed=counts[0],clean_changes=counts[1],background_changes=counts[2],
        sensor_changes=counts[3],changed=counts[4],zero_reason=reason,delta_l1=value,
        delta_l1_target=float(diff[mask].mean()),delta_l1_visible=float(diff[opened].mean()) if counts[0] else None,
        max_delta=int(diff.max()),outside_target=int(changed[~mask].sum()),foreground=int(changed[lab!=0].sum()))


def prefix(i):
    return dict(frame=i,allowed=0,clean_changes=0,background_changes=0,sensor_changes=0,
                changed=0,zero_reason='inherited_f0_f28',delta_l1=0.,delta_l1_target=0.,delta_l1_visible=None,
                max_delta=0,outside_target=0,foreground=0)


def finish_arm(root,mode,metadata,clip,reference,labels,static,records):
    dest=root/mode
    dest.mkdir()
    assert clip.shape==SHAPE and clip.dtype==np.uint8 and np.array_equal(clip[:29],reference[:29])
    assert len(records)==65 and [v['frame'] for v in records]==list(range(65))
    change=[v['changed'] for v in records]
    active=sum(change)
    total=float(sum(r['delta_l1'] for r in records)/65.)
    if active==0:
        assert mode=='no_ambient' and static['actual_old_l1']==0.
        info=dict(active=False,reason='structurally_identical_receiver',frames=records)
        save(dest/'inactive.json',info)
        return info
    assert total>0. and np.isfinite(total) and change[-1]>0
    diff=abs(clip.astype(np.int16)-reference)
    d=diff.any(3)
    assert d.sum((1,2)).tolist()==change and abs(diff.mean()-total)<1.e-12
    assert not d[labels!=0].any() and not d[:,labels[0]!=1].any()
    if mode=='no_ambient':
        assert change==metadata['changed'] and diff.mean()==metadata['mean_delta_l1']
    p=dest/'control.npz'
    with p.open('xb') as f:
        np.savez_compressed(f,xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels)
    archive=load(p)
    assert np.array_equal(archive['labels'],labels)
    assert np.array_equal(np.bitwise_xor.accumulate(archive['xor'],axis=0),clip)
    digest=sha(p)
    if mode=='no_ambient':
        assert digest==metadata['prior_sha256']
    assert digest!=metadata['control_sha256']
    values=dict(active=True,arm=mode,control_sha256=digest,prior_sha256=metadata['control_sha256'],
       carry_sha256=metadata['prior_sha256'],mean_delta_l1=float(diff.mean()),active_delta_l1=float(diff[d].mean()),
       target_delta_l1=float(diff[:,labels[0]==1].mean()),changed_pixels=active,active_frames=sum(v>0 for v in change),
       final_delta_l1=records[-1]['delta_l1_target'],positive_first_frame=next(i for i,x in enumerate(change) if x),
       labels_identical=65,rgb_prefix_identical=29,outside_target=0,foreground_changes=0,changed=change)
    rec=dict(metadata,**values)
    rec.update(receiver=dict(method=mode,ambient_enabled=False,full_information_gain=static['gain'],
        full_angular_inactive=static['angular_inactive'],input_clean_sha256=static['old_sha256' if mode=='no_ambient' else 'photo_sha256']),
        rows=records)
    save(dest/'complete.json',rec)
    print(mode,values,flush=True)
    return values


def render(protocol,row,folder):
    key=row['key']
    cam,pose,m,old,new,photo,expected,carried,labels,full,static=initialize(row,folder)
    mask=cam['target']
    visible=mask&(labels==0)
    assert visible.sum((1,2)).tolist()==full['exposed'] and np.array_equal(visible[64],mask)
    clips={arm:np.empty_like(expected) for arm in ARMS}
    data={arm:[prefix(i) for i in range(29)] for arm in ARMS}
    for arm in ARMS:
        clips[arm][:29]=carried[:29]
    replay=[dict(frame=i,origin='inherited_carry',labels_equal=True,matched=True) for i in range(29)]
    for i in range(29,65):
        exposed=visible[i]
        original=np.where(exposed[...,None],new,old)
        cam['clean']=original
        position,rgba,lab,info=exposure(cam,pose,m,i)
        assert np.array_equal(lab,labels[i]),(key,i,'labels')
        matched=view(cam,position,rgba,lab,original)
        assert np.array_equal(matched[0],expected[i]),(key,i,'full control')
        baseline=view(cam,position,rgba,lab,old)
        assert np.array_equal(baseline[0],carried[i]),(key,i,'original clean')
        # Independent full native invocation at two timestamps guards the shared shutter implementation.
        if i in (38,59):
            cam['clean']=original if i==38 else old
            ref,seg=frame(cam,i/2.,.12,pose_at=pose)
            assert np.array_equal(ref,expected[i] if i==38 else carried[i]) and np.array_equal(seg,lab)
            info['native_check']='full' if i==38 else 'no_ambient'
        # A negative control may be evaluated only after the full and old receiver have both matched.
        keep=np.where(exposed[...,None],photo,old)
        untouched=view(cam,position,rgba,lab,keep)
        assert np.array_equal(keep[exposed],cam['high'][exposed])
        for arm,bg,rgb in [('no_ambient',old,baseline),('keep_photo',keep,untouched)]:
            clips[arm][i]=rgb[0]
            r=compare(i,mask,lab,exposed,original,bg,matched,rgb)
            data[arm].append(r)
            print(key,arm,i,'visible',r['allowed'],'changed',r['changed'],'delta_l1',r['delta_l1'],
                  'zero_reason',r['zero_reason'],flush=True)
        replay.append(dict(info,frame=i,origin='coupled1_pose',matched=True,labels_equal=True,
                           open_mask_sha256=digest(exposed),image_sha256=digest(matched[0])))
        cam['clean']=old
    assert len(replay)==65 and sum(len(r['times12']) for r in replay[29:])==104
    assert all(digest(cam[k])==h for k,h in static['render_inputs'].items())
    assert np.array_equal(clips['no_ambient'],carried)
    save(folder/'replay.json',dict(sha256_full=row['control'],sha256_carry=row['carry'],frames=replay,
         labels_sha256=digest(labels),mask_sha256=digest(mask),threads=threadpool_info(),completed=stamp()))
    arms={a:finish_arm(folder,a,full,clips[a],expected,labels,static,data[a]) for a in ARMS}
    y,x=np.nonzero(mask)
    w=min(480,max(140,int(1.5*max(np.ptp(y)+1,np.ptp(x)+1))))
    left=int(np.clip((x.min()+x.max()-w)//2,0,640-w))
    top=int(np.clip((y.min()+y.max()-w)//2,0,480-w))
    box=np.s_[top:top+w,left:left+w]
    for i in SAMPLES:
        Image.fromarray(np.hstack([v[box] for v in (cam['high'],expected[i],clips['no_ambient'][i],
               clips['keep_photo'][i])])).save(folder/('f%d.png'%i))
    save(folder/'summary.json',dict(key=key,arms=arms,receiver=static,replay=sha(folder/'replay.json'),
         crop=[left,top,w,w],lock=sha(DEST/'lock.json'),full_match=65,prior_match=65,labels_equal=65))
    print('rendered f29..64, inherited f0..28, matched',key,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1].isalnum()
    tag,key=sys.argv[1:]
    root=DEST/'attempts'/tag
    protocol=verify(root)
    record,=[r for r in protocol['cases'] if r['key']==key]
    render(protocol,record,root/key)
    verify(root)
