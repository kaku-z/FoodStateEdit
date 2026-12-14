"""Development diagnostics on native decoder outputs, independent of prompt text and seed."""
from prepare_projected_pickup import (read,save,load,sha,scene,frame_mesh,apply,project,picture,OUT,DEV,
                                      HIST,KEYS,polygon,sys,cv2,np,Image)
from foodstateedit.video.contour_render import raster_depth_normal
from foodstateedit.utensils.natural_motion import plan_natural_motion
from scipy.ndimage import map_coordinates
import csv


def video(arm,key,seed):
    directory=OUT/'a100'/arm/('with_'+arm)/key/str(seed)
    p=directory/'raw.mp4'
    meta=read(directory/'complete.json')
    assert sha(p)==meta['raw_sha256'] and (meta['case'],meta['seed'])==(key,seed)
    n=meta['frames']
    a=cv2.VideoCapture(str(p))
    assert n in (33,65) and (n-1)*12==a.get(5)*32
    frames=[]
    for t in range(n):
        ok,x=a.read()
        assert ok and x.shape in ((288,384,3),(480,640,3))
        frames.append(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))
    assert not a.read()[0]
    a.release()
    return np.stack(frames)


def rectified(x):
    # Compare at the common camera scale and times, without motion interpolation.
    step=(len(x)-1)//32
    assert (step in (1,2)) and len(x[::step])==33
    return np.stack([cv2.resize(v,(384,288),interpolation=cv2.INTER_AREA) for v in x[::step]])


def geometry(k,version):
    s,d=scene(k)
    K=s['state']['intrinsics']
    W=s['W']
    if version=='legacy':
        p=DEV/'cause_diagnostics/assets'/k
        mesh=load(p/'payload.npz')
        old=load(p/'trajectory.npz')
        state=load(p/'source_state.npz')
        tool=load(p/'utensil_carry.npz')
        ninety_seven,stats=plan_natural_motion(s['kind'],mesh,tool,old,state,W,settle_grasp=True,fork_oblique=s['kind']=='fork')
        assert np.allclose(stats['final_pose'],read(DEV/'conditions'/k/'condition.json')['motion']['final_pose'],atol=1e-8)
        tr={k:v[::3] for k,v in ninety_seven.items()}
        s['state']=state
    elif version in ('seated24','glide24','yield24','clear24','legible24','arc24','lift24','roll24','balance24'):
        p=OUT/version/'conditions'/k
        dense=load(p/'motion65.npz')
        assert dense['poses_camera'].shape==(65,4,4) and dense['load_attached'].argmax()==30
        tr={a:dense[a][::2] for a in ('poses_camera','material_poses_camera')}
        mesh=load(p/'model.npz')
    else:
        assert version in ('transfer','native640','motion','return640','paced640','framed640')
        p=OUT/version/'conditions'/k
        tr=load(p/'trajectory.npz')
        mesh=s['model'] if version=='motion' else load(p/'model.npz')
    V=mesh['vertices_source']
    faces=mesh['faces']
    observed=mesh['observed_faces']
    z,_=raster_depth_normal(V,faces[observed],K,384,288)
    ys,xs=np.where(np.isfinite(z))
    X=(np.c_[xs+.5,ys+.5,np.ones(len(xs))]@np.linalg.inv(K).T)*z[ys,xs,None]
    labels=[];uv=[];visible=[]
    for t in range(33):
        P,M=tr['poses_camera'][t],tr['material_poses_camera'][t]
        if version in ('seated24','glide24','yield24','clear24','legible24','arc24','lift24','roll24','balance24'):
            tool=dict(vertices=dense['tool_vertices'][2*t],faces=dense['tool_faces'])
        else:
            tool=frame_mesh(s,tr,t)
        tz,_=raster_depth_normal(apply(P,tool['vertices']),tool['faces'],K,384,288)
        fz,_=raster_depth_normal(apply(M,V),faces,K,384,288)
        # Conservative visibility. A projected tool in the ray of a source
        # pixel makes that pixel inconclusive even if estimated depth is wrong.
        labels.append(np.where(np.minimum(fz,tz)==np.inf,0,np.where(fz<tz,1,2)).astype('uint8'))
        point=apply(M,X)
        xy=project(point,K)
        x,y=np.floor(xy).astype(int).T
        assert (x>=0).all() and (x<384).all() and (y>=0).all() and (y<288).all()
        valid=(labels[-1][y,x]==1)&(np.abs(fz[y,x]-point[:,2])<.004*W)
        safe=cv2.erode((labels[-1]==1).astype('uint8'),np.ones((3,3),np.uint8))>0
        v=np.zeros_like(z,bool)
        v[ys,xs]=valid&safe[y,x]
        grid=np.zeros((*z.shape,2),np.float32)
        grid[ys,xs]=xy-.5
        uv.append(grid)
        visible.append(v)
    return np.stack(labels),np.stack(uv),np.stack(visible)


def cache_geometry(dest):
    dest.mkdir()
    for k in KEYS:
        for ver in ('legacy','motion','transfer','native640'):
            labels,grid,visible=geometry(k,ver)
            print(k,ver,'surface',visible[28:].sum((1,2)),flush=True)
            np.savez_compressed(dest/(k+'_'+ver+'.npz'),labels=labels,grid=grid,visible=visible)


def chroma(x):
    x=np.asarray(x,float)
    return x/np.maximum(1,x.sum(-1,keepdims=True))


def gray(rgb):
    return rgb@np.array([.299,.587,.114])


def corr(a,b):
    u=a-a.mean()
    v=b-b.mean()
    assert np.linalg.norm(u)>0 and np.linalg.norm(v)>0
    return float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)))


def common(k,versions):
    s,d=scene(k)
    src=d['rgb']
    roi=d['target']
    meta=next(c for c in read(HIST/'frozen/protocol.json')['cases'] if c['id']==k)
    support=polygon(roi.shape,meta['support_polygon'])
    labels={key:load(OUT/'geometry_eval'/(k+'_'+key+'.npz')) for key in versions}
    valid=np.logical_and.reduce([v['visible'] for v in labels.values()])
    blocked=np.logical_or.reduce([(v['labels']>0) for v in labels.values()])
    result=[]
    for t in range(28,33):
        close=cv2.dilate(blocked[t].astype('uint8'),np.ones((5,5),np.uint8))>0
        # The same photo points must be visible on the transported surface in every arm.
        vis=roi&valid[t]
        cavity=roi&~close
        assert vis.sum()>12 and cavity.sum()>60,(k,t,int(vis.sum()),int(cavity.sum()))
        result.append(dict(frame=t,visible=vis,cavity=cavity))
    return src,support,labels,result


def terminal(frames,src,plate,grid,groups):
    rows=[]
    neutral=chroma(src[plate]).mean(0)
    for g in groups:
        t=g['frame']
        m=g['visible']
        cavity=g['cavity']
        rgb=frames[t]
        food=chroma(src[cavity]).mean(0)-neutral
        seen=chroma(rgb[cavity]).mean(0)-neutral
        assert food@food>.001
        residue=float((seen@food)/(food@food))
        x,y=grid[t,m].T
        sampled=np.column_stack([map_coordinates(rgb[...,j].astype(float),[y,x],order=1) for j in range(3)])
        a=gray(src[m]);b=gray(sampled)
        assert np.isfinite(b).all()
        rows.append(dict(frame=t,n_surface=int(m.sum()),n_source=int(cavity.sum()),
                         source_projection=residue,surface_luma_corr=corr(a,b),
                         mean_photo_luma_std=float(np.std(a)),surface_color_error=float(np.abs(chroma(sampled)-chroma(src[m])).mean())))
    return rows


def compare(dest,arms):
    dest.mkdir()
    all_rows=[]
    summaries=[]
    for k in KEYS:
        photo,plate,label,groups=common(k,set(arms.values()))
        for arm,version in arms.items():
            for seed in [11,23]:
                frames=rectified(video(arm,k,seed))
                rows=terminal(frames,photo,plate,label[version]['grid'],groups)
                data=dict(case=k,arm=arm,seed=seed)
                all_rows.extend(dict(data,**row) for row in rows)
                summary=dict(data,**{field:float(np.median([v[field] for v in rows])) for field in rows[0] if field!='frame'})
                summaries.append(summary)
                print(k.split('_')[0],arm,seed,'pixels',int(summary['n_surface']),int(summary['n_source']),
                      'residual',round(summary['source_projection'],3),'corr',round(summary['surface_luma_corr'],3),flush=True)
    save(dest/'metrics.json',dict(geometry=arms,frames=[28,29,30,31,32],per_frame=all_rows,clips=summaries))
    with (dest/'metrics.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)


if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='geometry':
        cache_geometry(OUT/'geometry_eval')
    else:
        compare(OUT/sys.argv[1],dict(x.split('=') for x in sys.argv[2:]))
