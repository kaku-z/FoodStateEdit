"""Photographic incident light and nearest-hit metal reflection. No frame or source identifier inputs."""
from glint_pose import np, cv2, numba
from foodstateedit.video.pickup_radiance import ray_tree, cast_first, unit, smooth
from foodstateedit.video.pickup_unseen import material
from foodstateedit.utensils.natural_motion import project
from foodstateedit.utensils.geometry import SpoonSpec, ForkSpec

Y=np.array([.2126,.7152,.0722])
SIDES=('room','load','relief','plane','steel')
WEIGHTS=np.array([.34,.15,.15,.13,.13,.05,.05])
OFFSETS=np.array([[0.,0.],[-.032,0.],[.032,0.],[0.,-.019],[0.,.019],[-.078,0.],[.078,0.]])
assert abs(WEIGHTS.sum()-1)<1.e-12 and np.max(abs(WEIGHTS@OFFSETS))<1.e-12


def field(cam,plate,fit):
    """Incident hemisphere. The finite directions and powers come only from this scene."""
    linear=(cam['high'].astype(float)/255.)**2.2
    lit=cv2.erode(plate.astype('uint8'),np.ones((7,7),np.uint8))>0
    assert not (lit&cam['target']).any() and lit.sum()>1000
    # Use relative plate radiance to set the grey scale. Specular colour is nearly neutral.
    diffuse=np.quantile(linear[lit],.65,axis=0)
    level=float((diffuse@Y)/cam['exposure'])
    assert level>0
    colour=.82+.18*diffuse/(diffuse@Y)
    mu=np.array(fit['incoming_mean'])
    sig=np.array(fit['spread'])
    gain=1.-np.exp(-2.2*fit['max_log_attenuation'])
    assert np.all(sig>.0) and 0.<gain<1.
    # Stereographic grid over the upper hemisphere in fixed plate coordinates.
    v,u=np.mgrid[-256:257,-256:257]/256.
    q=u*u+v*v
    grid=np.stack([2*u,2*v,1.-q],axis=-1)/(1.+q[...,None])
    x,y,z=grid.transpose(2,0,1)
    cos=np.maximum(0.,z)
    main=unit(np.r_[mu,1.])
    # Broad ceiling and indirect room light are unresolved by the penumbra fit.
    # Normalize their projected solid-angle mean from the observed support.
    ceiling=.10+1.80*cos**4+.87*np.maximum(grid@main,0.)**3
    projected=cos/(1.+q)**2
    avg=float((projected*ceiling).sum()/projected.sum())
    sky=level*(1.-.22*gain)*ceiling/(.86*avg)
    # Convert the slope density to projected solid angle. Log-shoulder the unresolved HDR emitter.
    peak=np.log1p(level*gain*(1.+mu@mu)**2/(2.*np.prod(sig)))
    slopes=grid[...,:2]/np.maximum(.04,z[...,None])
    bright=peak*np.exp(-.5*np.sum(((slopes-mu)/sig)**2,axis=2))
    # Positive, achromatic residuals on the observed ceramic locate additional specular directions.
    # Only component moments are used. No bitmap, projected contour or photo patch enters the sky.
    weight=lit.astype(float)
    blur=lambda image: cv2.GaussianBlur(image,(0,0),16.)
    mass=blur(weight)
    residual=linear-blur(linear*weight[...,None])/np.maximum(mass[...,None],1.e-8)
    contrast=residual.min(2)
    sigma=float(np.median(abs(contrast[lit]-np.median(contrast[lit])))/.67449)
    floor=max(.025,2.75*sigma)
    active=lit&(contrast>floor)&(mass>.45)
    n,idx,regions,_=cv2.connectedComponentsWithStats(active.astype('uint8'),connectivity=8)
    lamps=[]
    inv=np.linalg.inv(cam['K'])
    for i in np.flatnonzero(regions[:,4]>=16):
        if i==0:
            continue
        yy,xx=np.nonzero(idx==i)
        rays=unit(np.c_[xx+.5,yy+.5,np.ones(len(xx))]@inv.T)@cam['axes']
        rays[:,2]*=-1.
        weights=contrast[yy,xx]
        angular=rays[:,:2]/(1.+rays[:,2:])
        center=np.average(angular,weights=weights,axis=0)
        a=angular-center
        C=(a.T*weights)@a/weights.sum()+np.eye(2)*.008**2
        inverse=np.linalg.inv(C)
        strength=float(np.log1p(np.quantile(weights,.95)/(.04*cam['exposure'])))
        dx,dy=u-center[0],v-center[1]
        bright+=strength*np.exp(-.5*(dx**2*inverse[0,0]+2.*dx*dy*inverse[0,1]+dy**2*inverse[1,1]))
        lamps.append(dict(samples=len(weights),center=center.tolist(),covariance=C.tolist(),peak=strength))
    hdr=(sky+bright)[...,None]*colour
    border=np.zeros_like(plate)
    border[:10]=border[-10:]=border[:,:10]=border[:,-10:]=True
    rim=np.median(linear[border],axis=0)/cam['exposure']
    rim=.48*rim+.52*(rim@Y)
    assert np.isfinite(hdr).all() and hdr.min()>0
    return hdr,rim,dict(lit=int(lit.sum()),level=level,threshold=floor,source_strength=peak,source_center=mu.tolist(),
                        source_width=sig.tolist(),fraction=gain,plate_specular=lamps,offscreen_radiance=rim.tolist())


def ordered(tree,vertices,faces):
    """Preserve the native BVH's exact face order for attribute interpolation."""
    tri=vertices[faces].astype(float)
    tri[:,1:]-=tri[:,:1]
    table={p.tobytes():i for i,p in enumerate(tri)}
    assert len(table)==len(faces)
    ids=np.array([table[p.tobytes()] for p in tree[2]])
    assert np.array_equal(np.sort(ids),np.arange(len(faces))) and np.array_equal(tree[2],tri[ids])
    return ids


def build(cam,plate,fit):
    assert cam['kind'] in ('fork','spoon') and cam['shade_food'] is material
    sky,rim,info=field(cam,plate,fit)
    obj=cam['food']
    food=cam['ray_tree']
    ids=ordered(food,obj['vertices_source'],obj['faces'])
    metal=cam['mesh']
    tool=ray_tree(dict(vertices_source=metal['vertices'],faces=metal['faces']))
    fi=ordered(tool,metal['vertices'],metal['faces'])
    # Same height samples that the receiver uses for shadowing, now connected by triangles.
    # Exactly planar cells are represented by the analytic plate. Positive relief is explicit.
    h,w,_=cam['recv'].shape
    assert (h,w)==(288,384) and np.all(cam['recv'][:,:,2]>=0.)
    iy,ix=np.mgrid[:h,:w]
    grid=np.arange(h*w).reshape(h,w)
    left=grid[:-1,:-1].ravel()
    triangles=np.vstack([left[:,None]+np.array([0,1,w+1]),left[:,None]+np.array([0,w+1,w])])
    heights=cam['recv'][...,2].ravel()
    triangles=triangles[heights[triangles].max(1)>.001]
    assert len(triangles)>0
    p=cam['recv'].reshape(-1,3)*cam['W']@cam['axes'].T+cam['origin']
    elevations=ray_tree(dict(vertices_source=p,faces=triangles))
    si=ordered(elevations,p,triangles)
    coords=(np.stack([ix,iy],axis=2).reshape(-1,2)+.5)*(5./3.)-.5
    info.update(raised_triangles=len(triangles),load_triangles=len(ids),tool_triangles=len(fi),
                rms_radians=np.sqrt(WEIGHTS@OFFSETS**2).tolist(),scale='linear to sensor, same exposure')
    return dict(sky=sky,rim=rim,food=food,tool=tool,elevations=elevations,load_ids=ids,
                metal_normals=cam['tool_normals'][fi],elevated_uv=coords[triangles[si]],validation=[]),info


@numba.njit(cache=True)
def intersect(origins,ray,repeat,tree,eps,max_dist):
    """Moller-Trumbore first hit with triangle ID and barycentrics on the native threaded BVH."""
    box,links,tri=tree
    count=len(ray)
    ids=np.full(count,-1,np.int64)
    uv=np.empty((count,2),np.float64)
    dist=max_dist.copy()
    for i in range(count):
        o=i//repeat
        x,y,z=ray[i]
        j=0
        while j<len(box):
            start,end,jump=links[j]
            lo,hi=eps,dist[i]
            for k in range(3):
                a=box[j,0,k]-origins[o,k]
                b=box[j,1,k]-origins[o,k]
                d=ray[i,k]
                if abs(d)<1.e-12:
                    if a>0. or b<0.:
                        hi=-1.
                else:
                    t,u=a/d,b/d
                    lo=max(lo,min(t,u))
                    hi=min(hi,max(t,u))
            if lo>hi:
                j=jump
                continue
            for h in range(start,end):
                ax,ay,az=tri[h,1]
                bx,by,bz=tri[h,2]
                i0,i1,i2=y*bz-z*by,z*bx-x*bz,x*by-y*bx
                det=i0*ax+i1*ay+i2*az
                if abs(det)<1.e-16:
                    continue
                rx=origins[o,0]-tri[h,0,0]
                ry=origins[o,1]-tri[h,0,1]
                rz=origins[o,2]-tri[h,0,2]
                u=(rx*i0+ry*i1+rz*i2)/det
                if 0.<=u<=1.:
                    h0,h1,h2=ry*az-rz*ay,rz*ax-rx*az,rx*ay-ry*ax
                    v=(x*h0+y*h1+z*h2)/det
                    if 0.<=v<=1.-u:
                        t=(bx*h0+by*h1+bz*h2)/det
                        if eps<t<dist[i]:
                            dist[i]=t
                            ids[i]=h
                            uv[i,0]=u
                            uv[i,1]=v
            j+=1
    return dist,ids,uv


def interpolate(data,ids,st):
    block=data[ids]
    return block[:,0]+(block[:,1]-block[:,0])*st[:,0:1]+(block[:,2]-block[:,0])*st[:,1:2]


def bilinear(data,xy):
    x=np.clip(xy[:,0],0,data.shape[1]-1)
    y=np.clip(xy[:,1],0,data.shape[0]-1)
    a,b=x.astype(int),y.astype(int)
    c,d=np.minimum(a+1,data.shape[1]-1),np.minimum(b+1,data.shape[0]-1)
    s,t=(x-a)[:,None],(y-b)[:,None]
    return (1.-t)*((1.-s)*data[b,a]+s*data[b,c])+t*((1.-s)*data[d,a]+s*data[d,c])


def check_hits(state,origin,direction,repeat,tree,epsilon,dist,ids):
    # The independent native cast returns distances only. Check frontmost IDs before shading.
    if len(state['validation'])>=9:
        return
    n=min(1024,len(dist))
    index=np.linspace(0,len(dist)-1,n).astype(int)
    actual=cast_first(origin[index//repeat],direction[index],*tree,epsilon)
    seen=ids[index]>=0
    assert np.allclose(actual[seen],dist[index][seen],atol=1.e-12,rtol=1.e-11)
    assert not (actual[~seen]<dist[index][~seen]-1.e-12).any()
    state['validation'].append(dict(samples=n,hit=int(seen.sum()),triangles=len(tree[2])))


def trace(cam,model,P,M,points,rays,repeat,*,secondary=False):
    W=cam['W']
    n=cam['axes'][:,2]
    assert len(points)*repeat==len(rays)>0
    eps=.00010*W
    height=(points-cam['origin'])@n
    dot=rays@n
    dist=np.full(len(rays),np.inf)
    ids=np.zeros(len(rays),np.uint8)
    low=np.flatnonzero(dot < -1.e-6)
    t=-height[low//repeat]/dot[low]
    ok=t>eps
    dist[low[ok]]=t[ok]
    ids[low[ok]]=3
    # Every ray sees exactly one nearest opaque surface. The environment has zero weight on a hit.
    inv=np.linalg.inv(M[:3,:3]).T
    start=(points-M[:3,3])@inv
    direction=rays@inv
    dist,food,uv_f=intersect(start,direction,repeat,model['food'],eps,dist)
    check_hits(model,start,direction,repeat,model['food'],eps,dist,food)
    ids[food>=0]=1
    dist,relief,uv_r=intersect(points,rays,repeat,model['elevations'],eps,dist)
    check_hits(model,points,rays,repeat,model['elevations'],eps,dist,relief)
    ids[relief>=0]=2
    s0=(points-P[:3,3])@P[:3,:3]
    d0=rays@P[:3,:3]
    dist,steel,uv_s=intersect(s0,d0,repeat,model['tool'],eps,dist)
    check_hits(model,s0,d0,repeat,model['tool'],eps,dist,steel)
    ids[steel>=0]=4
    assert np.all(np.isfinite(dist)==(ids!=0))
    values=np.full_like(rays,np.nan)
    # Open rays see the fitted sources. Off-image downward rays see the measured surround.
    upper=np.flatnonzero((ids==0)&(dot>=0.))
    omega=rays[upper]@cam['axes']
    values[upper]=bilinear(model['sky'],256.*(1.+omega[:,:2]/(1.+omega[:,2:])))
    # Same overhead camera term as the baseline, now centred on the actual ray to the lens.
    eye=unit(-points)
    blocker=np.maximum(0.,(rays[upper]*eye[upper//repeat]).sum(1))
    values[upper]*=(1.-.76*np.exp(-(1.-blocker**2)/.042))[:,None]
    lower=(ids==3)|((ids==0)&(dot<0.))
    values[lower]=model['rim']
    plane=np.flatnonzero(ids==3)
    xy=points[plane//repeat]+dist[plane,None]*rays[plane]
    front=xy[:,2]>eps
    uv=project(xy[front],cam['K'])-.5
    active=plane[front]
    border=np.min(np.column_stack([uv, np.array([639.,479.])-uv]),axis=1)
    inside=border>0.
    use=active[inside]
    blend=smooth(border[inside]/16.)[:,None]
    values[use]+=blend*(bilinear(model['surface'],uv[inside])-values[use])
    ids[plane]=0
    ids[use]=3
    raised=np.flatnonzero(ids==2)
    xy=interpolate(model['elevated_uv'],relief[raised],uv_r[raised])
    values[raised]=bilinear(model['surface'],xy)
    hit=np.flatnonzero(ids==1)
    unseen=0
    if len(hit):
        f=model['load_ids'][food[hit]]
        q=points[hit//repeat]+dist[hit,None]*rays[hit]
        normals=unit(interpolate(cam['food']['corner_normals_source'],f,uv_f[hit])@inv.T)
        observed=cam['food']['observed_faces'][f]
        unseen=int((~observed).sum())
        # The view-independent emitted radiance of the same textured solid, including its hidden side.
        other=dict(cam,atlas=dict(cam['atlas'],telemetry=dict(nonzero=0,visible_samples=0,absolute_change=0.)))
        values[hit]=material(other,P,M,cam['mesh'],q,normals,observed)/cam['exposure']
    selfhit=np.flatnonzero(ids==4)
    bounce=np.zeros(5,np.int64)
    if len(selfhit):
        if secondary:
            # End the path after two reflection events with the rough multiple-scatter term.
            values[selfhit]=.11*model['rim']
        else:
            origin=points[selfhit//repeat]+dist[selfhit,None]*rays[selfhit]
            normal=unit(interpolate(model['metal_normals'],steel[selfhit],uv_s[selfhit]))@P[:3,:3].T
            cosine=(rays[selfhit]*normal).sum(1)
            out=unit(rays[selfhit]-2.*cosine[:,None]*normal)
            rad,secondary_ids,_,extra=trace(cam,model,P,M,origin,out,1,secondary=True)
            values[selfhit]=rad*(.78+.204*(1.-abs(cosine))**5)[:,None]
            bounce=np.bincount(secondary_ids,minlength=5)
            unseen+=extra
    assert np.isfinite(values).all() and values.min()>=0.
    return values,ids,bounce,unseen


def silver(cam,P,M,points,normals):
    eye=unit(-points)
    cosine=(normals*eye).sum(1)
    mirror=2.*cosine[:,None]*normals-eye
    tangent=unit(np.cross(mirror,P[:3,0]))
    across=np.cross(tangent,mirror)
    rays=unit(mirror[:,None,:]+OFFSETS[None,:,0:1]*tangent[:,None,:]+OFFSETS[None,:,1:]*across[:,None,:])
    model=cam['reflector']
    values,ids,bounces,hidden=trace(cam,model,P,M,points,rays.reshape(-1,3),len(WEIGHTS))
    light=(values.reshape(len(points),7,3)*WEIGHTS[None,:,None]).sum(axis=1)
    rgb=1.-np.exp(-cam['exposure']*1.33*(.011+light*(.78+.204*(1.-abs(cosine))**5)[:,None]))
    assert np.all((rgb>=0)&(rgb<=1))
    local=(points-P[:3,3])@P[:3,:3]/cam['W']
    if cam['kind']=='spoon':
        s=SpoonSpec()
        head=(local[:,0]/s.bowl_a)**2+(local[:,1]/s.bowl_b)**2<=1.01
    else:
        assert cam['kind']=='fork'
        head=local[:,0]>=-ForkSpec().tine_length
    direct=ids.reshape(len(points),7)
    counts=np.bincount(ids,minlength=5)
    focus=np.bincount(direct[head].ravel(),minlength=5)
    assert counts.sum()==len(points)*7 and focus.sum()==head.sum()*7 and counts[4]==bounces.sum()
    uv=project(points,cam['K'])
    xy=np.floor(uv).astype(int)
    assert np.all((xy>=0)&(xy<[640,480]))
    x,y=xy.T
    model['footprint'][y,x]=True
    if model['central']:
        representative=((uv-xy)>.5).all(1)
        select=representative&head
        model['head'][y[select],x[select]]=True
        model['local'][y[select],x[select]]=local[select]
        model['hit'][y[representative],x[representative]]=direct[representative,0]+1
    model['samples'].append(dict(sites=len(points),direct=counts.tolist(),head=focus.tolist(),
                                 second=bounces.tolist(),hidden=hidden))
    return rgb
