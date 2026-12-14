"""Read-only measurement of paired control files, same-pixel and same-metal shine, native crops."""
from glint_pose import (T, SOURCE, ROOT, Path, stage, run_cases, case, sys, np, cv2, Image, sha, load, save, read)
from PIL import ImageDraw, ImageFont
from scipy.spatial import cKDTree
from glint_pose import spoon_shell, forged_fork
from foodstateedit.utensils.geometry import utensil_mesh
from foodstateedit.utensils.natural_motion import project
from foodstateedit.video.pickup_radiance import cast_first, ray_tree, unit
from foodstateedit.video.contour_render import raster_depth_normal

Y=np.array([.2126,.7152,.0722])
THRESHOLD=215.
FRAMES=(12,22,28,38,48,56,64)


def summary(region,old,new):
    assert region.shape==old.shape[:-1]==new.shape[:-1] and region.dtype==bool
    if not region.any():
        return dict(n=0,reason='no pixels in this geometric class')
    x,y=old[region],new[region]
    return dict(n=len(x),old_rgb=x.mean(0).tolist(),new_rgb=y.mean(0).tolist(),
                delta_l1=float(abs(y.astype(np.int16)-x).mean()),
                changed=int(np.any(x!=y,axis=1).sum()),bright=[int(((a@Y)>=THRESHOLD).sum()) for a in (x,y)])


def tracking(frames,heads,points):
    glow=np.empty_like(heads)
    for i,rgb in enumerate(frames):
        glow[i]=heads[i]&((rgb@Y)>=THRESHOLD)
    streak=np.zeros_like(glow[0],dtype=np.uint8)
    peak=streak.copy()
    for mask in glow[28:]:
        streak=(streak+1)*mask
        peak=np.maximum(peak,streak)
    # Match only visible points, in 3D metal coordinates, without projecting or warping a frame.
    start=int(heads[:28].sum())
    xyz={}
    for i in range(28,65):
        stop=start+int(heads[i].sum())
        xyz[i]=points[start:stop]
        start=stop
    assert start==len(points)
    def pair(i,j):
        distance,ids=cKDTree(xyz[j]).query(xyz[i],workers=1)
        keep=distance<=.003
        p,q=glow[i][heads[i]][keep],glow[j][heads[j]][ids[keep]]
        common=heads[i]&heads[j]
        old,new=glow[i][common],glow[j][common]
        count=lambda a,b: dict(shared=len(a),both=int((a&b).sum()),either=int((a|b).sum()))
        return dict(first=i,last=j,metal=count(p,q),screen=count(old,new))
    pairs=[pair(28,i) for i in (36,44,52,60,64)]
    adjacent=[pair(i,i+1) for i in range(28,64)]
    return dict(max_fixed_frames=int(peak.max()),fixed_12_frames=int((peak>=12).sum()),
                always_bright=int((peak==37).sum()),bright_by_frame=glow.sum((1,2)).tolist(),
                shared_positions=pairs,adjacent=adjacent)


def native_first(job,source,kind,head,local,hit):
    """Independently reconstruct centre rays with the unmodified native distance kernel."""
    motion=load(Path(job['carry'])/'motion.npz')
    obj=load(Path(job['src'])/'surface.npz')
    W=float(source['W'])
    K=np.diag([5./3,5./3,1.])@source['K']
    if kind=='spoon':
        steel,N=spoon_shell(W)
    else:
        assert kind=='fork'
        tips=utensil_mesh(kind,scale=W)['keypoints']['tine_tips']/W
        steel,N=forged_fork(W,tips)
    assert np.array_equal(steel['faces'],motion['tool_faces'])
    tree=ray_tree(obj)
    checks=[]
    for i in (28,48,64):
        P,M=motion['poses_camera'][i],motion['material_poses_camera'][i]
        assert np.array_equal(steel['vertices'],motion['tool_vertices'][i])
        y,x=np.nonzero(head[i])
        start=int(head[:i].sum())
        q=local[start:start+len(x)].astype(float)*W
        p=q@P[:3,:3].T+P[:3,3]
        pixel_error=float(np.max(abs(project(p,K)-np.c_[x+.75,y+.75])))
        assert pixel_error<1.e-3
        v=steel['vertices']@P[:3,:3].T+P[:3,3]
        z,n=raster_depth_normal(v,steel['faces'],np.diag([2.,2.,1.])@K,1280,960,N@P[:3,:3].T)
        n=n[2*y+1,2*x+1]
        assert np.isfinite(z[2*y+1,2*x+1]).all()
        eye=unit(-p)
        R=unit(2.*n*(eye*n).sum(1,keepdims=True)-eye)
        inv=np.linalg.inv(M[:3,:3]).T
        d=cast_first((p-M[:3,3])@inv,R@inv,*tree,.0001*W)
        load_hit=hit[i,y,x]==2
        assert not (load_hit&~np.isfinite(d)).any(), (i,int((load_hit&~np.isfinite(d)).sum()))
        checks.append(dict(frame=i,sites=len(x),max_projection_error_px=pixel_error,
             nearest_load=int(load_hit.sum()),all_load_hits=int(np.isfinite(d).sum()),
             blocked_before_load=int((~load_hit&np.isfinite(d)).sum())))
    assert sum(r['nearest_load'] for r in checks)>0
    return checks


def audit(base,key,dest):
    job,old_meta=case(key)
    folder=base/key
    dest.mkdir()
    rec=read(folder/'complete.json')
    report=read(folder/'statistics.json')
    assert rec['tool']==key.split('_')[1] and rec['relative_volume_error']<1.e-8
    assert rec['control_sha256']==sha(folder/'control.npz')
    # The archive is written after statistics. Its checksum and two measured deltas are on the receipt.
    extra={name:rec[name] for name in ('control_sha256','mean_delta_l1','active_delta_l1')}
    assert not (extra.keys()&report['metrics'].keys())
    assert rec['metrics']==dict(report['metrics'],**extra)==read(base/'summary.json')['cases'][key]
    assert rec['metrics']['maps_sha256']==sha(folder/'rays.npz')
    assert rec['prior_sha256']==old_meta['control_sha256']
    assert all(rec[k]==old_meta[k] for k in ('request','binding','orientation','pose_sha256','receiver','exposed','parent'))
    a,b=(load(d/key/'control.npz') for d in [SOURCE,base])
    assert set(a)==set(b)=={'xor','labels'}
    labels=a['labels']
    assert np.array_equal(labels,b['labels']) and labels.shape==(65,480,640) and labels.dtype==np.uint8
    old,new=a['xor'],b['xor']
    for image in [old,new]:
        assert image.shape==(65,480,640,3) and image.dtype==np.uint8
        np.bitwise_xor.accumulate(image,axis=0,out=image)
    source=load(Path(job['src'])/'scene.npz')
    target=source['target']
    assert np.array_equal(old[0],source['photo']) and np.array_equal(old[0],new[0])
    data=load(folder/'rays.npz')
    hit,head,local=data['hit'],data['head'],data['local']
    assert np.array_equal(hit>0,labels==2) and not np.any(head&(labels!=2))
    assert local.shape==(int(head.sum()),3) and np.isfinite(local).all()
    delta=abs(new.astype(np.int16)-old)
    assert delta.mean()==rec['mean_delta_l1']>0 and delta.any(-1).sum((1,2)).tolist()==rec['changed']
    assert delta[delta.any(-1)].mean()==rec['active_delta_l1']>0
    assert report['metrics']['outside_psf']==0
    totals=np.zeros(5,np.int64)
    for i,r in enumerate(report['rows']):
        assert r==read(folder/('f%02d.json'%i)) and r['previous_max_error']==r['label_changes']==0
        assert r['frame']==i and delta[i].mean()==r['delta_l1']
        n=r['prior']['metal_rays']
        totals+=r['counts']['direct']
        assert sum(r['counts']['direct'])==n and n==7*sum(x['sites'] for x in r['shutter'])
        assert int(head[i].sum())==r['head']['size']
        assert n==0 or delta[i].mean()>0
    assert len(report['rows'])==65 and totals.tolist()==report['metrics']['direct']
    del delta
    # At least two optical pixels inside the central-ray food reflection, for a conservative colour diagnostic.
    inset=np.stack([cv2.erode(((h==2)&m).astype(np.uint8),np.ones((5,5),np.uint8))>0 for h,m in zip(hit,head,strict=True)])
    late=target&(labels[48:]==0).all(0)
    assert late.any()
    mask=np.broadcast_to(late,labels[48:].shape)
    measured=dict(meta=sha(folder/'complete.json'),verified_frames=65,labels_changed=0,max_control_error=0,
                  same_photo=True,native_first=native_first(job,source,rec['tool'],head,local,hit),
                  late_source=summary(mask,old[48:],new[48:]),
                  load_reflection=summary(inset[28:],old[28:],new[28:]),
                  tracking=[tracking(clip,head,local) for clip in (old,new)])
    for i,r in enumerate(report['rows']):
        for arm,h in enumerate(r['highlights']):
            n=measured['tracking'][arm]['bright_by_frame'][i]
            assert n==(h['bright'] if h is not None else 0)
    save(dest/'evidence.json',measured)
    return dict(verification=sha(dest/'evidence.json'),old_sha256=rec['prior_sha256'],new_sha256=rec['control_sha256'],
                fixed_12_frames=[q['fixed_12_frames'] for q in measured['tracking']],
                fixed_all_frames=[q['always_bright'] for q in measured['tracking']],
                reflection=measured['load_reflection'],source=measured['late_source'])


def panel(base,dest,keys):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    ids=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    columns=len(keys)
    assert columns==2
    img=Image.new('RGB',(64+columns*677,112+len(FRAMES)*176+45),'#f3f4f2')
    draw=ImageDraw.Draw(img)
    for j,key in enumerate(keys):
        x=60+677*j
        draw.text((x,18),key,font=font,fill='#183840')
        for t,caption in enumerate(['原联合控制','实物交点反射','中心射线的最近交点']):
            draw.text((x+222*t,65),caption,font=font,fill='#183840')
        for i,frame in enumerate(FRAMES):
            y=108+i*176
            draw.text((12,y+76),'f%02d'%frame,font=ids,fill='#183840')
            with Image.open(base/key/('f%02d.png'%frame)) as panel:
                assert panel.size==(666,170)
                img.paste(panel,(x,y))
    for i,(c,label) in enumerate(zip(['#ffA021','#3cb085','#3473bd','#b44084','#aebdd0'],
                                     ['移动食物','盘上起伏','可见平面','金属自身','环境'],strict=True)):
        x=60+220*i
        y=img.height-40
        draw.rectangle((x,y,x+17,y+17),fill=c)
        draw.text((x+26,y-3),label,font=ids,fill='#183840')
    img.save(dest/'comparison.png')


if __name__=='__main__':
    assert len(sys.argv)==3
    subject,tag=sys.argv[1:]
    source=T/subject
    assert source.parent==T and subject.startswith('glint_steel')
    keys=list(read(source/'summary.json')['cases'])
    folder,stamp=stage(tag,[Path(__file__).name,'glint_pose.py'],
                       dict(keys=keys,source=subject,source_sha=sha(source/'summary.json'),
                            brightness=THRESHOLD,frames=FRAMES))
    panel(source,folder,keys)
    run_cases(folder,stamp,keys,lambda key,dest:audit(source,key,dest))
