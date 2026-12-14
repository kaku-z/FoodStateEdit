"""Conservative polygonal contact covers, including a continuum of released bulk strains."""
from tip_patch_data import np,run,sys,save,MU,BUDGET,RAYS,H,W_MM,force_cone,box_margin,normalized,beta,SCALE,_ray
from tip_patch_mesh import released,surface
from numba import njit
from scipy.spatial import ConvexHull

TOL=1.e-11


def tool_faces(d,j):
    f=d.tool['faces']
    return (d.tool['vertices']/d.W)[f[f[:,0]//62==j]]


def inside(points,faces):
    # Winding via signed solid angles. Rigid tool mesh vertices are not on the food.
    v=faces[None]-points[:,None,None]
    length=np.linalg.norm(v,axis=-1)
    assert length.min()>1.e-10
    z=v/length[:,:,:,None]
    a,b,c=z.transpose(2,0,1,3)
    n=(np.cross(a,b)*c).sum(2)
    q=1.+(a*b+b*c+c*a).sum(2)
    turns=np.arctan2(n,q).sum(1)/(2*np.pi)
    assert np.max(np.abs(turns-np.rint(turns)))<1.e-7
    return np.abs(turns)>.5


def near_pairs(U,T,half):
    a,b=T.min(1)-half-TOL,T.max(1)+half+TOL
    c,d=U.min(1),U.max(1)
    return np.nonzero(np.all((b[None]>=c[:,None])&(a[None]<=d[:,None]),axis=2))


@njit(cache=False)
def clip(U,I,J,N,R):
    # Each extra half-space adds at most one polygon vertex.
    nmax=N.shape[1]+6
    pts=np.empty((len(I)*nmax,3))
    index=np.empty(len(I)*nmax,np.int64)
    cur=np.empty((nmax,3))
    nxt=np.empty_like(cur)
    total=0
    for z in range(len(I)):
        i,j=I[z],J[z]
        cur[:3]=U[i]
        count=3
        for k in range(N.shape[1]):
            if count==0:
                break
            x,y,w=N[j,k]
            cap=R[j,k]
            end=0
            for l in range(count):
                a,b,c=cur[l]
                X,Y,Z=cur[(l+1)%count]
                low=x*a+y*b+w*c-cap
                high=x*X+y*Y+w*Z-cap
                if low<=0.:
                    nxt[end,0]=a; nxt[end,1]=b; nxt[end,2]=c
                    end+=1
                if (low<0. and high>0.) or (high<0. and low>0.):
                    part=low/(low-high)
                    nxt[end,0]=a+(X-a)*part
                    nxt[end,1]=b+(Y-b)*part
                    nxt[end,2]=c+(Z-c)*part
                    end+=1
            assert end<nmax
            count=end
            cur,nxt=nxt,cur
        if count:
            for j2 in range(count):
                pts[total]=cur[j2]
                index[total]=i
                total+=1
    return pts[:total].copy(),index[:total].copy()


def planes(T,N,half):
    # Every face of food triangle plus an axis-aligned box is bounded by these
    # directions. A conservative superset would suffice for the dual certificate.
    edges=np.roll(T,-1,axis=1)-T
    cross=np.cross(edges[:,:,None],np.eye(3)).reshape(len(T),9,3)
    normals=np.concatenate((np.broadcast_to(np.eye(3),(len(T),3,3)),N[:,None],cross),axis=1)
    normals=normals/np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1.e-13)
    normals=np.concatenate((normals,-normals),axis=1)
    bounds=(T@normals.transpose(0,2,1)).max(1)+np.abs(normals)@half+TOL
    return normals,bounds


def half_sweep(d,eta0,eta1):
    R=d.P[0,:3,:3]
    eigen,V=np.linalg.eigh(R.T@d.M[0,:3,:3]@R)
    scalar=np.maximum(eigen**(-eta0),eigen**(-eta1))*np.abs(np.log(eigen))
    # Each material point moves at most this far in each tool coordinate from
    # the midpoint. Convexity permits taking the maximum over original vertices.
    return .5*(eta1-eta0)*((np.abs((d.Y-d.C)@V)*scalar)@np.abs(V.T)).max(0)


def cover(d,eta0,eta1,h):
    assert 0.<=eta0<=eta1<=1. and h>=0.
    mid=.5*(eta0+eta1)
    T,N=released(d,mid)
    half=half_sweep(d,eta0,eta1)+h
    M,r=planes(T,N,half)
    records=[]
    for side in range(2):
        U=tool_faces(d,side)
        normals,_=surface(U)
        I,J=near_pairs(U,T,half)
        p,idx=clip(U,I,J,M,r)
        # Interior of U intersect food can contain a tool vertex. All other
        # extreme points lie on a food boundary or the boundary of the tube.
        vertices,inv=np.unique(U.reshape(-1,3),axis=0,return_inverse=True)
        take=inside(vertices,T)[inv].reshape(-1)
        extra=U.reshape(-1,3)[take]
        ix=np.repeat(np.arange(len(U)),3)[take]
        p=np.vstack((p,extra))
        idx=np.r_[idx,ix]
        if len(p):
            assert np.max(np.abs(np.einsum('ij,ij->i',p-U[idx,0],normals[idx])))<1.e-8
        records.append(dict(side=side,p=p,n=normals[idx],facet=idx,interior=len(extra),half=half))
    return records


def capacity_cover(d,records,check_all=False):
    p=np.vstack([k['p'] for k in records])
    n=np.vstack([k['n'] for k in records])
    out=dict(points=[len(k['p']) for k in records],inside_vertices=[k['interior'] for k in records],
             facet_counts=[len(np.unique(k['facet'])) for k in records],half_mm=(W_MM*records[0]['half']).tolist())
    if any(len(k['p'])==0 for k in records):
        return dict(out,status='at_least_one_empty_side')
    # Thin duplicate vertices for the trial LP only. Verify the chosen dual on
    # *all* cover vertices below, including all incident facet normals.
    _,i=np.unique(np.round(np.c_[p,n],10),axis=0,return_index=True)
    G=force_cone([(p[i],n[i])],d.C,MU,count=RAYS)
    b=d.D[d.worst]
    value,u,price,error=_ray(G,np.c_[G.T*SCALE,-np.ones(G.shape[1])],np.zeros(6),b,1.)
    assert abs(price-value)<1.e-7 and abs(u@b-1.)<1.e-7
    # Exact support of the *circular* Coulomb cone, convex as a function
    # of position when the facet normal and dual vector are fixed.
    v=u[:3]+np.cross(u[3:],p-d.C)
    g=(v*n).sum(1)+MU*np.linalg.norm(np.cross(v,n),axis=1)
    upper=float(max(0.,g.max())+1.e-9)
    assert upper>0 and upper>=value-1.e-7
    dot=d.D@u
    required=dot/upper
    record=dict(out,status='all_frames_excluded' if required.min()>BUDGET else
                ('transfer_excluded' if required.max()>BUDGET else 'inconclusive'),
                num_trial_points=len(i),beta12_trial=value,dual=u.tolist(),residual=error,
                demand_projection=dot.tolist(),circular_support=upper,all_lower_mg=required.tolist(),
                minimum_mg=float(required.min()),f34_mg=float(required[d.worst]))
    if check_all:
        vals=np.array([beta(G,bj) for bj in d.D])
        record['all_beta12_trial']=vals.tolist()
    return record


def solve(d,out):
    tests=[]
    cases=[(0.,0.,0.),(0.,0.,H),(.25,.25,0.),(.5,.5,0.),(.75,.75,0.),(1.,1.,0.)]
    for a,b,h in cases:
        q=cover(d,a,b,h)
        eq=capacity_cover(d,q)
        print('cover',a,b,h,eq['points'],eq['status'],eq.get('f34_mg'),eq.get('minimum_mg'),flush=True)
        tests.append(dict(start=a,end=b,h_W=h,**eq))
    save(out/'covers.json',tests)


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],solve)

