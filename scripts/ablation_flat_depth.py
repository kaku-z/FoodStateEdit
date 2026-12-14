"""One constant optical depth scale, fitted at the static binding instant only."""
from ablation_flat_geometry import (np,cv2,sys,OUT,apply,project,raster_depth_normal,frozen,stage,
                                     fit,transport,motion_state,masks,save)


def optical_sheet(plane,rho):
    return dict(plane,vertices_source=rho*plane['vertices_source'])


def optical_matrix(M,rho):
    g = M.copy()
    g[:3,3] *= rho
    return g


def optical(cam,m,plane,q,C,raw,flat):
    # Fit one scalar for the depth test, not for projected texture motion.
    # It is invariant for all center poses and all subframes.
    K,W = cam['K'],cam['W']
    V,F = cam['food']['vertices_source'],cam['food']['faces']
    tool,P,M = motion_state(m,28)
    assert abs(C@q-1.)<1.e-12
    vu,vf,vp = apply(P,tool['vertices']),apply(M,V),apply(M,plane['vertices_source'])
    uv = project(np.vstack([vf,vp]),K)
    x0,y0 = np.maximum(0,np.floor(uv.min(0)-4).astype(int))
    x1,y1 = np.minimum([640,480],np.ceil(uv.max(0)+4).astype(int))
    w,h = 2*(x1-x0),2*(y1-y0)
    assert min(w,h)>0
    Kh = np.array([[2.,0.,-2*x0],[0.,2.,-2*y0],[0.,0.,1.]])@K
    z0 = cv2.resize(cam['bg_depth'][y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_NEAREST)
    zf = raster_depth_normal(vf,F,Kh,w,h)[0]
    zp = raster_depth_normal(vp,plane['faces'],Kh,w,h)[0]
    zt = raster_depth_normal(vu,tool['faces'],Kh,w,h)[0]
    zone = np.isfinite(zf)&np.isfinite(zp)&np.isfinite(zt)&(zt<=z0+.001*W)
    truth = zt[zone]<zf[zone]
    cut = zt[zone].astype(float)/zp[zone].astype(float)
    # Constrain the virtual sheet to measured front relief and the transport plane.
    lo,hi = float(np.min(raw[:,2]/flat[:,2])),1.
    assert 0.<lo<hi
    a,b = 1./flat[:,2],1./raw[:,2]
    prior = float(np.clip((a@a)/(a@b),lo,hi))
    # The ordering loss is constant on (cut[i],cut[i+1]]. An empty zone gives
    # one admissible interval and zero ordering loss for every scale, by definition.
    order = np.argsort(cut)
    u = cut[order]
    loss = np.r_[truth.sum(),truth.sum()+np.cumsum(1-2*truth[order].astype(np.int64))]
    edges = np.unique(np.r_[lo,u[(u>=lo)&(u<hi)],hi])
    left = np.r_[lo,np.nextafter(edges[:-1],hi)]
    right = edges
    rho = np.clip(prior,left,right)
    err = loss[np.searchsorted(u,rho,side='left')]
    i = np.lexsort((rho,abs(1./rho-1./prior),err))[0]
    scale = float(rho[i])
    assert int(err[i])==np.count_nonzero((cut<scale)!=truth)
    assert lo<=scale<=hi and err[i]<=np.count_nonzero((cut<prior)!=truth)
    assert np.max(abs(apply(optical_matrix(M,scale),scale*plane['vertices_source'])-scale*vp))<1.e-10
    return scale,dict(bind_frame=28,shared_pixels_2x=len(cut),in_front_2x=int(truth.sum()),
        scale=scale,lsq_scale=prior,lower_scale=lo,upper_scale=hi,
        mismatches_2x=int(err[i]),lsq_mismatches_2x=int(np.count_nonzero((cut<prior)!=truth)),
        center_mismatches_2x=int(np.count_nonzero((cut<1.)!=truth)))


def probe(tag):
    folder = OUT/tag
    folder.mkdir(parents=True)
    rows = []
    for j in frozen():
        k = j['key']
        rec,x,s,cam,m,rgb,labels = stage(j,folder/k)
        tool = motion_state(m,28)[0]
        plane,q,C,raw,flat,info = fit(cam,'center')
        H,test = transport(cam,m,plane,q,C,raw,flat)
        rho,order = optical(cam,m,plane,q,C,raw,flat)
        sheet = optical_sheet(plane,rho)
        samples = {}
        for frame in (28,29,38,59,64):
            P,M = m['poses_camera'][frame],m['material_poses_camera'][frame]
            G = optical_matrix(M,rho)
            label,report = masks(cam,sheet,tool,P,G)
            base = labels[frame]
            orig = int((base==1).sum())
            visible = int((label==1).sum())
            report.update(original=orig,visible=visible,area_ratio=visible/orig,
                xor_food=int(((label==1)^(base==1)).sum()),xor_tool=int(((label==2)^(base==2)).sum()),
                open_target=int((cam['target']&(label==0)).sum()),target_pixels=int(cam['target'].sum()))
            samples[str(frame)] = report
        rec = dict(key=k,**info,**test,optical=order,labels=samples)
        rows.append(rec)
        save(folder/k/'geometry.json',rec)
        print(k,'rho',round(rho,5),'LS',round(order['lsq_scale'],5),'fit samples',order['shared_pixels_2x'],
              'center/LS/fitted',order['center_mismatches_2x'],order['lsq_mismatches_2x'],order['mismatches_2x'],
              'f29 food/tool',samples['29']['xor_food'],samples['29']['xor_tool'],
              'area64',round(samples['64']['area_ratio'],2),'late covered',samples['64']['target_pixels']-samples['64']['open_target'])
    assert len(rows)==10
    save(folder/'summary.json',rows)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    probe(sys.argv[1])

