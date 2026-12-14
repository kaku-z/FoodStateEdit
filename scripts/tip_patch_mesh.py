"""Common physical quadrature for analytical rounded rods and their original triangular mesh."""
from tip_patch_data import np,normalized,save,sys,run,MU,H,W_MM
from numba import njit


@njit(cache=False)
def intersections(O,D,T):
    """One-sided ray parameter, first intersection and first distinct exit; all distances in W."""
    n=len(O)
    first=np.full(n,np.inf)
    second=np.full(n,np.inf)
    ix=np.full(n,-1,np.int64)
    jx=np.full(n,-1,np.int64)
    for k in range(len(T)):
        v=T[k,0]; a=T[k,1]-v; b=T[k,2]-v
        for j in range(n):
            x,y,z=O[j,0]-v[0],O[j,1]-v[1],O[j,2]-v[2]
            l,m,h=D[j,0],D[j,1],D[j,2]
            p=m*b[2]-h*b[1]
            q=h*b[0]-l*b[2]
            r=l*b[1]-m*b[0]
            det=p*a[0]+q*a[1]+r*a[2]
            if abs(det)<1.e-18:
                continue
            u=(x*p+y*q+z*r)/det
            if u< -1.e-10 or u>1.+1.e-10:
                continue
            i=y*a[2]-z*a[1]
            o=z*a[0]-x*a[2]
            w=x*a[1]-y*a[0]
            f=(l*i+m*o+h*w)/det
            if f< -1.e-10 or u+f>1.+1.e-10:
                continue
            s=(b[0]*i+b[1]*o+b[2]*w)/det
            if s<=1.e-10:
                continue
            if s<first[j]-1.e-10:
                second[j]=first[j]
                jx[j]=ix[j]
                first[j]=s
                ix[j]=k
            elif s>first[j]+1.e-10 and s<second[j]:
                second[j]=s
                jx[j]=k
    return first,second,ix,jx


def surface(faces):
    m=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    v=float((faces[:,0]*m).sum()/6)
    assert abs(v)>1.e-8
    return np.sign(v)*normalized(m),abs(v)


def released(d,eta):
    # eta=0: recorded uniform strain. eta=1: restore original shape about the recorded centre.
    assert 0.<=eta<=1.
    R=d.P[0,:3,:3]
    A=R.T@d.M[0,:3,:3]@R
    l,V=np.linalg.eigh(A)
    assert np.allclose(l,d.stretch)
    inv=(V*l**(-eta))@V.T
    world=d.C+(d.Y-d.C)@inv.T
    faces=world[d.F]
    normals,volume=surface(faces)
    assert abs(volume/d.vol-1)<1.e-9
    return faces,normals


def probes(d,side,level):
    # Arc length spacing on the spherical cap and along the shaft at the same resolution.
    assert side in (0,1) and isinstance(level,int) and level>=4
    e=d.axis[side]; a,b=d.rods[side]
    y=np.array([0.,1.,0.])
    radial=normalized(y-(y@e)*e)
    right=np.cross(e,radial)
    nt=4*level
    theta=(np.arange(nt)+.5)*2*np.pi/nt
    transverse=np.cos(theta[:,None])*radial+np.sin(theta[:,None])*right
    r=.009
    alpha=.008/np.linalg.norm(b-a)
    step=r*np.pi/(2*level)
    reach=np.max((d.Y-d.C)@e)/.92+np.linalg.norm(d.C-a)+.002
    # Check every surface against the finite longitudinal domain when probing it below.
    ns=int(np.ceil(reach/step))
    s=(np.arange(-level,ns)+.5)*step
    cap=s<0
    lam=np.minimum(s/r,0.)
    offset=np.maximum(0.,s)
    direction=(np.cos(lam[:,None,None])*transverse[None]+np.sin(lam[:,None,None])*e).reshape(-1,3)
    axispoint=np.repeat(a+offset[:,None]*e,nt,axis=0)
    radius=np.repeat(r+alpha*offset,nt)
    cap=np.repeat(cap,nt)
    normals=normalized(direction-np.outer((~cap)*alpha,e))
    area=radius*np.repeat(np.cos(lam),nt)*step*2*np.pi/nt*np.where(cap,1.,np.sqrt(1.+alpha**2))
    assert np.max(abs((direction*direction).sum(1)-1.))<1.e-12
    assert np.all(area>0.) and np.allclose(axispoint[cap],a)
    f=d.tool['faces']
    assert np.all((f//62)==(f[:,0]//62)[:,None])
    T=(d.tool['vertices']/d.W)[f[f[:,0]//62==side]]
    ntool,_=surface(T)
    rmesh,other,face,_=intersections(axispoint,direction,T)
    assert np.isfinite(rmesh).all() and np.isinf(other).all() and np.all(face>=0)
    nmesh=ntool[face]
    jac=np.einsum('ij,ij->i',nmesh,direction)
    assert jac.min()>.9 and np.all(rmesh<=radius+1.e-9)
    # Radial area Jacobian is proportional to radius squared on the cap and radius on the side.
    geom=area*(rmesh/radius)**np.where(cap,2.,1.)*np.einsum('ij,ij->i',normals,direction)/jac
    return dict(side=side,e=e,a=a,offset=axispoint,direction=direction,cap=cap,face=face,reach=ns*step,
                ideal=(radius,normals,area),mesh=(rmesh,nmesh,geom),step=step,
                angle=np.tile(theta,len(s)),arc=np.repeat(s,nt))


def cast(d,probe,eta):
    T,n=released(d,eta)
    assert np.max((T-probe['a'])@probe['e'])<probe['reach']
    o=probe['offset']; w=probe['direction']
    r0,r1,i,j=intersections(o,w,T)
    valid=i>=0
    assert np.array_equal(valid,j>=0), (int(valid.sum()),int((j>=0).sum()))
    assert np.all((w[valid]*n[i[valid]]).sum(1)<0.)
    assert np.all((w[valid]*n[j[valid]]).sum(1)>0.)
    assert np.all(r1[valid]>r0[valid])
    return (r0,r1,i,j,n)


def patch(d,probe,hit,base,model,h):
    assert model in ('ideal','mesh') and h in (0.,H)
    r0,r1,i,j,n=hit
    radius,normals,area=probe[model]
    gap=r0-radius
    good=gap<h
    ids=np.flatnonzero(good)
    point=probe['offset'][good]+radius[good,None]*probe['direction'][good]
    tool=normals[good]
    inward=-n[i[good]]
    cos=np.clip(np.einsum('ij,ij->i',tool,inward),-1.,1.)
    original=-d.normals[i[good]]
    cos_at_same_face=np.clip(np.einsum('ij,ij->i',tool,original),-1.,1.)
    ray_thickness=r1[good]-r0[good]
    overlap=-gap[good]
    assert np.isfinite(ray_thickness).all() and np.all(ray_thickness>0)
    # A second intersection nearer than the tool surface signals that a thin
    # appendage would be cut through, not merely indented.
    source=base[0][good]-radius[good]
    return dict(side=np.full(len(ids),probe['side'],np.int32),id=ids,p=point,n=tool,food=inward,
                face=i[good],area=area[good],s=(point-probe['a'])@probe['e'],theta=probe['angle'][good],
                cap=probe['cap'][good],delta=overlap,thickness=ray_thickness,
                gap_existing=source,strain=np.maximum(0.,overlap)/ray_thickness,
                alpha_deg=np.rad2deg(np.arccos(cos)),alpha_at_same_face_deg=np.rad2deg(np.arccos(cos_at_same_face)),
                observed=d.observed[i[good]],bottom=d.bottom[i[good]],rod_face=probe['face'][good])


def describe(q):
    n=len(q['p'])
    if not n:
        return dict(samples=0)
    area=q['area']; weights=area/area.sum()
    assert np.all(area>0)
    def share(x):
        return float(weights@x.astype(float))
    def stats(x):
        assert x.shape==(n,) and np.isfinite(x).all()
        ids=np.argsort(x)
        return [float(x.min()),float(x[ids[np.searchsorted(np.cumsum(weights[ids]),.50)]]),float(x.max())]
    good=np.isfinite(q['gap_existing'])
    return dict(samples=n,area_mm2=float(area.sum()*W_MM**2),cap_fraction=share(q['cap']),
                s_mm=stats(q['s']*W_MM),normal_difference_deg=stats(q['alpha_deg']),
                same_material_face_deg=stats(q['alpha_at_same_face_deg']),
                inward_5deg=share(q['alpha_deg']<=5.),inward_10deg=share(q['alpha_deg']<=10.),
                inward_mu=share(q['alpha_deg']<=np.rad2deg(np.arctan(MU))),
                inside_two_cones=share(q['alpha_deg']<=np.rad2deg(2*np.arctan(MU))),
                radial_overlap_mm=stats(q['delta']*W_MM),food_chord_mm=stats(q['thickness']*W_MM),
                compression=stats(q['strain']),puncture_fraction=share(q['strain']>=1.),
                old_ray_miss_fraction=share(~good),old_gap_above_h_fraction=share(q['gap_existing']>H),
                observed_fraction=share(q['observed']),bottom_fraction=share(q['bottom']),
                beyond_bulk_strain_fraction=share(q['strain']>.08))


def joined(pair):
    assert len(pair)==2 and set(pair[0])==set(pair[1])
    return {k:np.concatenate([p[k] for p in pair]) for k in pair[0]}


def scan(d,out):
    level=24
    results=[]
    for side in (0,1):
        probe=probes(d,side,level)
        base=cast(d,probe,0.)
        for eta in (0.,.25,.5,.75,1.):
            hit=base if eta==0. else cast(d,probe,eta)
            for model in ('ideal','mesh'):
                h=H if eta==0. else 0.
                p=patch(d,probe,hit,base,model,h)
                np.savez_compressed(out/f'{model}_{side}_{int(100*eta)}.npz',**p)
                q=describe(p)
                results.append(dict(side=side,model=model,release=eta,h_W=h,**q))
                print(side,eta,model,q['samples'], end=' ',flush=True)
                if q['samples']:
                    for field in ('area_mm2','s_mm','normal_difference_deg','compression','old_gap_above_h_fraction'):
                        print(np.round(q[field],3),end=' ')
                print(flush=True)
    save(out/'surface.json',dict(caps=level,theta=4*level,tests=results))


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],scan)

