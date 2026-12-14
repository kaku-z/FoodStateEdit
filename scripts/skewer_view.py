"""Fixed source texture and rim samples, plus a depth-order test at the entry of each tine."""
from skewer_core import np, cv2, hits, apply, project, HELD, LATE
from scipy.ndimage import distance_transform_edt


def signatures(g):
    # Photometric gradients, local deviations and colour contrast are measured
    # away from the mixed rim. The fourth component is geometric boundary only.
    target = g.cam['target']
    y,x = np.nonzero(target)
    xy = np.c_[x+.5,y+.5]
    pix = g.scene['photo'].astype(float)
    assert min(x.min(),y.min(),639-x.max(),479-y.max()) >= 1
    core = distance_transform_edt(target)[y,x] >= 2.2
    l,r,u,d = pix[y,x-1],pix[y,x+1],pix[y-1,x],pix[y+1,x]
    edge = np.linalg.norm(np.c_[r-l,d-u],axis=1)/2
    spot = np.linalg.norm(pix[y,x]-(l+r+u+d)/4,axis=1)
    tone = np.linalg.norm(pix[y,x]-np.median(pix[y[core],x[core]],axis=0),axis=1)
    weight = np.array([edge*core,spot*core,tone*core,~core],dtype=float)
    assert (weight.sum(1)>0).all()
    weight /= weight.sum(1)[:,None]
    z = hits(g.V,g.F[g.food['observed_faces']],g.K,xy)[0]
    src = np.c_[xy,np.ones(len(xy))]@np.linalg.inv(g.K).T*z[:,None]
    assert np.isfinite(src).all() and abs(project(src,g.K)-xy).max()<1.e-8
    g.features, g.eligible, g.points = weight, {}, src
    for t in HELD:
        a = apply(g.M[t],src)
        q = project(a,g.K)
        depth = hits(apply(g.M[t],g.V),g.F,g.K,q)[0]
        assert np.isfinite(depth).all() and (q>=0).all() and (q<[640,480]).all()
        i,j = q.astype(np.int64).T
        active = ((a[:,2]-depth)<=1.e-8*g.W)&(depth<=g.cam['bg_depth'][j,i]+.001*g.W)
        assert active.sum()>=32
        g.eligible[t] = q[active],depth[active],weight[:,active]
    # Sample the real forged tine centreline, including the curved section.
    rings = g.tool['vertices'][:4*14*16].reshape(4,14,16,3).mean(2)/g.W
    assert abs(rings[:,0,:]-g.tip).max()<1.e-8 and np.all(np.diff(rings[:,:,0],axis=1)<0)
    line = np.linspace(0,.105,71)
    g.tines = g.W*np.array([np.stack([np.interp(line,-row[:,0],a) for a in row.T],1) for row in rings])


def signature(g,P,t):
    q,z,w = g.eligible[t]
    tool = hits(apply(P,g.tool['vertices']),g.tool['faces'],g.K,q)[0]
    blocked = tool < z
    loss = w@blocked
    return np.r_[loss, loss@np.array([.35,.20,.25,.20])]


def exposure(g,C):
    rows = np.stack([signature(g,g.M[t]@C,t) for t in HELD])
    assert rows.shape == (37,5) and (rows>=0).all() and (rows<1.+1.e-9).all()
    names = ('edge','spot','tone','rim','loss')
    def avg(x):
        return dict(zip(names,x.mean(0),strict=True))
    return dict(held=avg(rows),late=avg(rows[-len(LATE):]),terminal=avg(rows[-1:]),
                rows=rows, fields=list(names),frames=HELD,
                cost=float(.7*rows[-len(LATE):,-1].mean()+.3*rows[:,-1].mean()))


def penetration_view(g, C, depths, t):
    """A hidden tip followed by at least two projected pixels of visible steel."""
    P = g.M[t]@C
    xy = project(apply(P,g.tines.reshape(-1,3)),g.K)
    assert (xy>0).all() and (xy<[640,480]).all()
    zf = hits(apply(g.M[t],g.V),g.F,g.K,xy)[0]
    zt = hits(apply(P,g.tool['vertices']),g.tool['faces'],g.K,xy)[0]
    u,v = xy.astype(np.int64).T
    receiver = g.cam['bg_depth'][v,u]+.001*g.W
    food = ((zf <= zt)&(zf <= receiver)).reshape(4,-1)
    steel = ((zt < zf)&(zt <= receiver)).reshape(4,-1)
    path = xy.reshape(4,-1,2)
    cues = []
    for d,points,f,s in zip(depths,path,food,steel,strict=True):
        if d < .015 or not f[0]:
            cues.append(False)
            continue
        # Find the first visible emergence and check resolved runs on both sides.
        slots = np.flatnonzero(~f)
        if len(slots)==0:
            cues.append(False)
            continue
        j = slots[0]
        k = j
        while k < len(s) and s[k]:
            k += 1
        cues.append(bool(k>j and np.linalg.norm(points[0]-points[j-1])>=1.
                         and np.linalg.norm(points[k-1]-points[j])>=2.))
    return np.asarray(cues,dtype=bool)


def evidence(g,C,depths):
    ts = np.r_[28,LATE]
    cue = np.stack([penetration_view(g,C,depths,t) for t in ts])
    return dict(frames=ts, visible_crossings=cue, at_bind=int(cue[0].sum()),
                late_mean=float(cue[1:].sum(1).mean()), late_min=int(cue[1:].sum(1).min()))


def landing(g,C):
    t=64
    P = g.M[t]@C
    from foodstateedit.video.contour_render import raster_depth_normal
    food = raster_depth_normal(apply(g.M[t],g.V),g.F,g.K,640,480)[0]
    steel = raster_depth_normal(apply(P,g.tool['vertices']),g.tool['faces'],g.K,640,480)[0]
    valid = np.isfinite(food)
    assert valid.sum()>50 and np.isfinite(steel).any()
    target = g.cam['target']
    return dict(visible=float((food<steel).sum()/valid.sum()),
                blocked=int((valid & (food>=steel)).sum()), load_px=int(valid.sum()),
                over_source=int(np.isfinite(np.minimum(food,steel))[target].sum()))
