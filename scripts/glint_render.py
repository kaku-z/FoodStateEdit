"""Paired replay. The original and measured steel see the exact same shutter, meshes and receiver."""
from glint_pose import (T, ROOT, SOURCE, DELTA, Path, sys, time, np, cv2, Image, prepare, motion_state,
                        calibrated_scene, forged_fork, spoon_shell, case, stage, run_cases, read, sha, load, save)
from coupled_pickup import calibrate, chromatic_scale, foreground, finish, complete_surfaces, complete_ambient
from foodstateedit.video.native_pickup import receiver, layer
from foodstateedit.video.pickup_finish import polished
from glint_optics import build, silver, SIDES, Y, project

PICKS=(12,22,28,38,48,56,64)
PALETTE=np.array([[20,23,25],[174,189,208],[255,160,33],[60,176,133],[52,115,189],[180,64,132]],np.uint8)


def setup(key,dest,poses):
    job,rec=case(key)
    request,x,s,target=prepare(Path(job['src']),rec['tool'],dest)
    assert request==rec['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    flight=load(Path(job['carry'])/'motion.npz')
    tool=motion_state(flight,28)[0]
    geom,normals=forged_fork(cam['W'],s['fork_tips']) if rec['tool']=='fork' else spoon_shell(cam['W'])
    assert np.array_equal(geom['vertices'],tool['vertices']) and np.array_equal(geom['faces'],tool['faces'])
    cam.update(mesh=tool,tool_normals=normals)
    pose_root=T/poses/key
    check=read(pose_root/'complete.json')
    assert check==read(pose_root.parent/'summary.json')['cases'][key]
    assert check['motion_sha256']==rec['pose_sha256'] and check['delta12']==DELTA
    assert sha(pose_root/'samples.npz')==check['sha256']
    samples=load(pose_root/'samples.npz')['poses']
    assert samples.shape==(65,3,2,4,4) and samples.dtype==np.float64
    assert np.max(abs(flight['poses_camera']-samples[:,0,0]))<1.e-8
    assert np.max(abs(flight['material_poses_camera']-samples[:,0,1]))<1.e-8
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    light=finish(cam,rgb=True)
    assert cam['shade_tool'] is polished
    complete_surfaces(cam,s['state'])
    new,stat,_=complete_ambient(cam,s['state'],plate)
    assert stat==rec['receiver']
    arrays=load(SOURCE/key/'control.npz')
    prior,labels=arrays['xor'],arrays['labels']
    assert prior.shape==(65,480,640,3) and labels.shape==(65,480,640) and prior.dtype==labels.dtype==np.uint8
    np.bitwise_xor.accumulate(prior,axis=0,out=prior)
    assert np.array_equal(prior[0],x['photo']) and np.array_equal(labels[0],x['target'])
    model,info=build(cam,plate,light)
    info.update(prior=rec['control_sha256'],pose=check,sky_exposure=cam['exposure'],psf=cam['psf'],
                incoming=cam['incoming'].tolist(),side_order=SIDES)
    save(dest/'optics.json',info)
    print('calibration',info,flush=True)
    return cam,model,samples,prior,labels,rec,new


def exposure(cam,model,poses,i):
    # native_pickup.frame with two native layer integrations sharing the same receiver.
    tool=cam['mesh']
    P,M=poses[0]
    bg=receiver(cam,tool,P,M)
    model.update(surface=(bg.astype(float)/255.)**2.2/cam['exposure'],samples=[],footprint=np.zeros((480,640),bool),
                 head=np.zeros((480,640),bool),hit=np.zeros((480,640),np.uint8),local=np.zeros((480,640,3)))
    optical=dict(cam,reflector=model,shade_tool=silver)
    before=cam['radiance_log'].copy()
    pairs=[]
    for k,camera in enumerate((cam,optical)):
        model['central']=True
        rgba,lab=layer(camera,tool,P,M,2,cam['psf'])
        if k==0:
            expected=lab
        else:
            assert np.array_equal(lab,expected)
        if 0<i<63:
            rgba*=4/9
            model['central']=False
            for p,m in poses[1:]:
                rgba+=(5/18)*layer(camera,tool,p,m,2,cam['psf'])[0]
        a=rgba[...,3:]
        if k==0:
            alpha=a
        else:
            assert np.array_equal(alpha,a)
        lin=rgba[...,:3]+(1.-a)*(bg/255)**2.2
        image=np.clip(255*np.clip(lin,0,1)**(1/2.2)+.5,0,255).astype('uint8')
        pairs.append(camera['rest'](camera,tool,P,M,lab,image))
    log=cam['radiance_log']
    legacy={name:log[name]-before[name] for name in ('metal_rays','food_intersections')}
    return pairs,lab,legacy


def highlights(image,model):
    mask=model['head']
    if not mask.any():
        return None
    lum=image@Y
    bright=mask&(lum>=215.)
    count=int(bright.sum())
    out=dict(mean=float(lum[mask].mean()),percentiles=np.quantile(lum[mask],[.05,.5,.95,.99]).tolist(),
             bright=count,fraction=count/int(mask.sum()),largest_area=0,diameter=0.,centroid=None,local=None)
    if count:
        _,cc,area,_=cv2.connectedComponentsWithStats(bright.astype('uint8'),connectivity=8)
        k=1+np.argmax(area[1:,4])
        cloud=np.argwhere(cc==k)[:,::-1].astype('float32')
        rect=cv2.minAreaRect(cloud)
        out.update(largest_area=int(area[k,4]),diameter=float(max(rect[1])),centroid=cloud.mean(0).tolist(),
                   local=model['local'][cc==k].mean(0).tolist())
    return out


def telemetry(i,pair,labels,photo_mask,model,legacy,psf):
    before,after=pair
    diff=abs(after.astype(np.int16)-before)
    active=np.any(diff>0,axis=2)
    tool=labels==2
    load=labels==1
    opened=photo_mask&(labels==0)
    head=model['head']
    assert np.array_equal(model['hit']>0,tool),int(((model['hit']>0)!=tool).sum())
    assert not (head&~tool).any()
    support=cv2.dilate(model['footprint'].astype(np.uint8),np.ones((2*int(np.ceil(4*psf))+1,)*2,np.uint8))>0
    assert not np.any(active&~support),(i,int((active&~support).sum()))
    stats=model['samples']
    counts={k:sum((np.array(row[k]) for row in stats),start=np.zeros(5,np.int64)) for k in ('direct','head','second')}
    n=int(counts['direct'].sum())
    assert legacy['metal_rays']==n and n==7*sum(row['sites'] for row in stats)
    assert n==0 or (np.isfinite(diff.mean()) and diff.mean()>0.),(i,n)
    change=lambda m:dict(size=int(m.sum()),changed=int((active&m).sum()),mean_delta_l1=float(diff[m].mean()) if m.any() else None)
    return dict(frame=i,changed=int(active.sum()),delta_l1=float(diff.mean()),prior=legacy,
                counts={k:v.tolist() for k,v in counts.items()},hidden=int(sum(r['hidden'] for r in stats)),
                shutter=stats,tool=change(tool),head=change(head),load=change(load),opened=change(opened),
                optical_spill=change(active&~tool),outside_psf=int((active&~support).sum()),
                highlights=[highlights(rgb,model) for rgb in pair])


def panel(cam,P,pair,model):
    center=np.zeros(3)
    if cam['kind']=='fork':
        center[0]=-.071*cam['W']
    u,v=np.rint(project(P[:3,:3]@center+P[:3,3],cam['K'])).astype(int)
    w,h=222,170
    x,y=int(np.clip(u-w//2,0,640-w)),int(np.clip(v-h//2,0,480-h))
    area=np.s_[y:y+h,x:x+w]
    cut=[z[area] for z in pair]
    chart=PALETTE[model['hit'][area]]
    return np.hstack([*cut,chart])


def overview(rows):
    a=np.sum([r['counts']['direct'] for r in rows],axis=0)
    b=np.sum([r['counts']['head'] for r in rows],axis=0)
    c=np.sum([r['counts']['second'] for r in rows],axis=0)
    legacy=sum(r['prior']['food_intersections'] for r in rows)
    assert a.sum()>b.sum()>0 and a[1]>0 and legacy>0 and a[4]==c.sum()
    out=dict(frames=len(rows),side_order=SIDES,rays=int(a.sum()),direct=a.tolist(),head=b.tolist(),secondary=c.tolist(),
             previous_hit=float(legacy/a.sum()),load_hit=float(a[1]/a.sum()),head_hit=float(b[1]/b.sum()),
             hidden=int(sum(r['hidden'] for r in rows)),outside_psf=int(sum(r['outside_psf'] for r in rows)))
    for tag in ('tool','head','load','opened'):
        use=[r[tag] for r in rows if r[tag]['size']>0]
        n=sum(r['size'] for r in use)
        out[tag+'_stats']=dict(pixels=n,changed=sum(r['changed'] for r in use),
                               mean_delta_l1=sum(r['size']*r['mean_delta_l1'] for r in use)/n)
    attached=[r for r in rows if r['frame']>=28 and r['head']['size']>0]
    out['attached_highlights']=[]
    for arm in (0,1):
        h=[r['highlights'][arm] for r in attached]
        out['attached_highlights'].append(dict(frames=len(h),mean_luma=float(np.mean([v['mean'] for v in h])),
            fraction=float(np.mean([v['fraction'] for v in h])),max_area=max(v['largest_area'] for v in h),
            mean_extent_px=float(np.mean([v['diameter'] for v in h]))))
    return out


def render(key,dest,pose_dir,full):
    cam,model,samples,prior,labels,rec,new=setup(key,dest,pose_dir)
    static=cam['clean']
    clip=prior.copy()
    chosen=list(range(1,65)) if full else list(PICKS)
    rows=[]
    images=[]
    if full:
        model.update(samples=[],head=np.zeros((480,640),bool),hit=np.zeros((480,640),np.uint8),
                     footprint=np.zeros((480,640),bool))
        first=telemetry(0,(prior[0],clip[0]),labels[0],cam['target'],model,dict(metal_rays=0,food_intersections=0),cam['psf'])
        first.update(previous_max_error=0,label_changes=0)
        rows.append(first)
        save(dest/'f00.json',first)
        hit_codes=np.zeros_like(labels)
        heads=np.zeros_like(labels,dtype=bool)
        local=[]
    for i in chosen:
        t=time.monotonic()
        if i>=29:
            cam['clean']=np.where((cam['target']&(labels[i]==0))[...,None],new,static)
        pair,lab,legacy=exposure(cam,model,samples[i],i)
        err=abs(pair[0].astype(np.int16)-prior[i])
        assert np.array_equal(lab,labels[i]) and err.max()==0,(i,key,int((lab!=labels[i]).sum()),int(err.max()),float(err.mean()))
        clip[i]=pair[1]
        if full:
            hit_codes[i]=model['hit']
            heads[i]=model['head']
            local.append(model['local'][model['head']].astype(np.float32))
        record=telemetry(i,pair,lab,cam['target'],model,legacy,cam['psf'])
        record.update(previous_max_error=int(err.max()),label_changes=int((lab!=labels[i]).sum()))
        rows.append(record)
        save(dest/('f%02d.json'%i),record)
        print('frame',i,'seconds',round(time.monotonic()-t,3),'active',record['changed'],'head',record['head'],
              'rays',record['counts']['direct'],'hidden',record['hidden'],'delta_l1',record['delta_l1'],flush=True)
        if i in PICKS:
            image=panel(cam,samples[i,0,0],pair,model)
            images.append(image)
            Image.fromarray(image).save(dest/('f%02d.png'%i))
    assert len(model['validation'])==9
    save(dest/'cast_check.json',model['validation'])
    Image.fromarray(np.vstack(images)).save(dest/'comparison.png')
    report=overview(rows)
    if full:
        assert np.array_equal(hit_codes>0,labels==2) and not (heads&(labels!=2)).any()
        sites=np.vstack(local)
        assert sites.shape==(int(heads.sum()),3)
        with (dest/'rays.npz').open('xb') as f:
            np.savez_compressed(f,hit=hit_codes,head=heads,local=sites)
        report['maps_sha256']=sha(dest/'rays.npz')
    save(dest/'statistics.json',dict(metrics=report,rows=rows))
    print('statistics',report,flush=True)
    if full:
        assert np.array_equal(clip[0],cam['high']) and len(rows)==65
        diff=abs(clip.astype(np.int16)-prior)
        active=diff.any(3)
        assert diff.mean()>0 and diff[active].mean()>0 and not active[0].any()
        assert int(active.sum())==sum(r['changed'] for r in rows)
        filename=dest/'control.npz'
        with filename.open('xb') as f:
            np.savez_compressed(f,xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels)
        saved=load(filename)
        assert np.array_equal(saved['labels'],labels)
        assert np.array_equal(np.bitwise_xor.accumulate(saved['xor'],axis=0),clip)
        report.update(control_sha256=sha(filename),mean_delta_l1=float(diff.mean()),active_delta_l1=float(diff[active].mean()))
        save(dest/'complete.json',dict(rec,prior_sha256=rec['control_sha256'],changed=active.sum((1,2)).tolist(),
              control_sha256=report['control_sha256'],mean_delta_l1=report['mean_delta_l1'],active_delta_l1=report['active_delta_l1'],
              method='photo-calibrated metal, first opaque hit',labels_identical=65,first_identical=True,metrics=report))
    return report


if __name__=='__main__':
    assert len(sys.argv)>=5
    tag,pose_dir,mode,*keys=sys.argv[1:]
    assert mode in ('probe','control') and pose_dir.startswith('glint_pose') and pose_dir[len('glint_pose'):].isdigit()
    assert (T/pose_dir).parent==T
    folder,stamp=stage(tag,['glint_pose.py','glint_optics.py',Path(__file__).name],
                        dict(keys=keys,poses=pose_dir,mode=mode,frames=PICKS))
    run_cases(folder,stamp,keys,lambda key,dest:render(key,dest,pose_dir,mode=='control'))
