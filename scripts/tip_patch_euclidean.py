"""Tight outer bound on contact after local indentation, plus the existing *Euclidean* band H."""
from tip_patch_data import np,sys,save,run,H,MU,BUDGET
from tip_patch_mesh import released,surface
from tip_patch_cover import (tool_faces,inside,near_pairs,clip,half_sweep,capacity_cover,TOL)
from itertools import product


def euclidean_cover(d,a,b,h=H):
    # For each normal v, support(V + sweep_box + h B2) is
    # max_i v.x_i + |v|.delta + h||v||. Using only finitely many
    # such planes *enlarges* the contact footprint.
    T,N=released(d,(a+b)/2)
    delta=half_sweep(d,a,b)
    diag=np.array([v for v in product((-1.,0.,1.),repeat=3) if v>(0.,0.,0.)])
    assert diag.shape==(13,3)
    axes=np.broadcast_to(diag,(len(T),13,3))
    edges=np.roll(T,-1,axis=1)-T
    perp=np.cross(edges[:,:,None],diag).reshape(len(T),-1,3)
    M=np.concatenate((N[:,None],axes,perp),axis=1)
    M/=np.maximum(np.linalg.norm(M,axis=2,keepdims=True),1.e-13)
    M=np.concatenate((M,-M),axis=1)
    r=(T@M.transpose(0,2,1)).max(1)+np.abs(M)@delta+h*np.linalg.norm(M,axis=2)+TOL
    contact=[]
    for side in range(2):
        U=tool_faces(d,side)
        normals,_=surface(U)
        I,J=near_pairs(U,T,delta+h)
        p,idx=clip(U,I,J,M,r)
        vertices,inv=np.unique(U.reshape(-1,3),axis=0,return_inverse=True)
        take=inside(vertices,T)[inv].reshape(-1)
        p=np.vstack((p,U.reshape(-1,3)[take]))
        idx=np.r_[idx,np.repeat(np.arange(len(U)),3)[take]]
        contact.append(dict(side=side,p=p,n=normals[idx],facet=idx,interior=int(take.sum()),half=delta+h))
    return contact


def solve(d,out):
    leaves=[]
    candidates=[(0.,1.,0)]
    logs=[]
    while candidates:
        a,b,l=candidates.pop()
        q=capacity_cover(d,euclidean_cover(d,a,b))
        assert q['status']!='at_least_one_empty_side'
        print(a,b,q['status'],'f34',q['f34_mg'],'min',q['minimum_mg'],flush=True)
        logs.append(dict(lo=a,hi=b,depth=l,**q))
        if q['f34_mg']>BUDGET+.0001 or l>=7:
            leaves.append(logs[-1])
        else:
            mid=.5*(a+b)
            candidates.extend([(mid,b,l+1),(a,mid,l+1)])
    assert leaves[0]['lo']==0. and leaves[-1]['hi']==1.
    assert all(x['hi']==y['lo'] for x,y in zip(leaves,leaves[1:]))
    low=min(x['f34_mg'] for x in leaves)
    save(out/'cover_tree.json',logs)
    save(out/'intervals.json',dict(h_W=H,frame=34,lower_mg=low,leaves=leaves,
                                verdict='excluded' if low>BUDGET else 'inconclusive'))


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],solve)

