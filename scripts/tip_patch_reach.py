"""One-sided lower bounds on additional bulging needed for a local pressure explanation."""
from tip_patch_data import np,sys,run,save,H,W_MM,BUDGET,MU,force_cone,SCALE,_ray,normalized
from tip_patch_euclidean import euclidean_cover


def separate(d,contacts):
    # Each cut is an actual extremal Coulomb traction at a cover vertex.
    # Exclusion requires a check against the full circular cone, not the 12 rays.
    p=np.vstack([r['p'] for r in contacts])
    n=np.vstack([r['n'] for r in contacts])
    _,ix=np.unique(np.round(np.c_[p,n],10),axis=0,return_index=True)
    G=force_cone([(p[ix],n[ix])],d.C,MU,count=12)
    b=d.D[d.worst]
    lines=[]
    for k in range(40):
        beta,u,price,err=_ray(G,np.c_[G.T*SCALE,-np.ones(G.shape[1])],np.zeros(6),b,1.)
        v=u[:3]+np.cross(u[3:],p-d.C)
        c=(v*n).sum(1)
        tangent=v-c[:,None]*n
        strength=c+MU*np.linalg.norm(tangent,axis=1)
        upper=float(strength.max()+1.e-9)
        assert abs(u@b-1)<1.e-8 and upper>=beta-1.e-7
        lines.append(dict(index=k,beta_lower_cover=beta,beta_upper_cover=upper,dual=u.tolist()))
        if upper*BUDGET<1.:
            return dict(status='excluded',normal_lower_mg=float(1./upper),cuts=lines)
        if beta*BUDGET>=1.:
            return dict(status='optimistic_outer_cover_only',cuts=lines)
        ids=np.flatnonzero(strength>beta+1.e-9)
        assert len(ids)
        f=n[ids]+MU*normalized(tangent[ids])
        X=np.c_[f,np.cross(p[ids]-d.C,f)].T
        assert np.min(u@X-beta)>0.
        G=np.hstack((G,X))
    raise AssertionError('No separating certificate for this cover')


def evaluate(d,out):
    rows=[]
    # A physically possible footprint must be contained in the corresponding
    # dilated cover. The search below is a diagnostic, never a permitted h change.
    for eta in (0.,1.):
        lo=H; hi=1./W_MM
        checks=[]
        def test(h):
            q=separate(d,euclidean_cover(d,eta,eta,h))
            checks.append(dict(distance_W=h,distance_mm=h*W_MM,**q))
            return q['status']=='excluded'
        assert test(lo) and not test(hi)
        while (hi-lo)*W_MM>.002:
            m=(lo+hi)*.5
            if test(m):
                lo=m
            else:
                hi=m
        assert any(q['distance_W']==lo and q['status']=='excluded' for q in checks)
        print('eta',eta,'strict lower distance mm',lo*W_MM,'total at original h',checks[0]['normal_lower_mg'],flush=True)
        rows.append(dict(eta=eta,strict_lower_mm=lo*W_MM,additional_above_H_mm=(lo-H)*W_MM,
                         first_noncertificate_mm=hi*W_MM,tests=checks))
    save(out/'reach.json',dict(frame=d.worst+30,tests=rows))


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],evaluate)

