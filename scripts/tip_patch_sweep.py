"""Adaptive certificates for a continuum of local-vs-bulk strain assignments at fixed mass and poses."""
from tip_patch_data import run,sys,save,np,BUDGET,MU,H
from tip_patch_cover import cover,capacity_cover
from time import perf_counter


def support(d,records,dual):
    u=np.array(dual)
    assert abs(u@d.D[d.worst]-1.)<1.e-7
    p=np.vstack([k['p'] for k in records])
    n=np.vstack([k['n'] for k in records])
    if len(p)==0:
        return 0.
    v=u[:3]+np.cross(u[3:],p-d.C)
    return float(max(0.,((v*n).sum(1)+MU*np.linalg.norm(np.cross(v,n),axis=1)).max())+1.e-9)


def adaptive(d,h,depth):
    start=perf_counter()
    last=cover(d,1.,1.,h)
    witness=capacity_cover(d,last)
    u=np.array(witness['dual'])
    limits=d.D@u/BUDGET
    stack=[(0.,1.,0)]
    leaves=[]; tested=[]
    while stack:
        a,b,k=stack.pop()
        records=cover(d,a,b,h)
        bound=support(d,records,u)
        test=dict(first=a,last=b,level=k,upper=bound,half_mm=(records[0]['half']*250).tolist(),
                  points=[len(r['p']) for r in records])
        tested.append(test)
        if bound<limits.min()-1.e-8:
            leaves.append(dict(test,status='all_frames_excluded'))
            continue
        if k<depth:
            m=(a+b)/2.
            stack.extend([(m,b,k+1),(a,m,k+1)])
            continue
        sub=capacity_cover(d,records)
        leaves.append(dict(test,local_certificate=sub,status=sub['status']))
    assert leaves[0]['first']==0. and leaves[-1]['last']==1.
    assert all(x['last']==y['first'] for x,y in zip(leaves,leaves[1:]))
    upper=max(x['upper'] for x in leaves)
    assert upper>0.
    requirement=d.D@u/upper
    result=dict(eta='[0,1]',h_W=h,maximum_depth=depth,fixed_witness=witness,
                leaves=leaves,subdivisions=len(tested)-len(leaves),
                worst_union_support=upper,union_lower_mg=requirement.tolist(),
                minimum_union_mg=float(requirement.min()),f34_union_mg=float(requirement[d.worst]),
                excluded_leaves=sum(x['status']=='all_frames_excluded' for x in leaves),
                elapsed_s=perf_counter()-start)
    print('release',h,len(leaves),'excluded on every frame',result['excluded_leaves'],
          'union min',requirement.min(),'f34',requirement[d.worst],perf_counter()-start,flush=True)
    return result


def solve(d,out):
    save(out/'material.json',adaptive(d,0.,7))
    save(out/'with_tolerance.json',adaptive(d,H,4))


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],solve)

