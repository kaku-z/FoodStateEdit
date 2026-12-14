"""Closest distances of the two true meshes and of the counterfactual axial-line pressure centres."""
from tip_patch_data import np,sys,save,read,sha,run,OUT,H,RAYS,W_MM,MU,SCALE,normalized,clearance
from tip_patch_cover import near_pairs,tool_faces
from tip_patch_mesh import surface
from scipy.optimize import linprog


def project(p,T):
    u=T[:,1]-T[:,0]; v=T[:,2]-T[:,0]
    n=normalized(np.cross(u,v))
    delta=((p-T[:,0])*n).sum(1)
    q=p-delta[:,None]*n
    positive=[np.sum(np.cross(T[:,(i+1)%3]-T[:,i],q-T[:,i])*n,axis=1)>=-1.e-14 for i in range(3)]
    return q,np.all(positive,axis=0)


def pt_edge(p,x,y):
    e=y-x
    return x+np.clip(((p-x)*e).sum(1)/(e*e).sum(1),0.,1.)[:,None]*e


def near_point(p,T,N,n):
    # Tied incident triangles are retained when the minimiser is an edge or a vertex.
    query=p[None]
    q,valid=project(query,T)
    dist=np.where(valid,np.linalg.norm(q-query,axis=1),np.inf)
    for k in range(3):
        u=pt_edge(query,T[:,k],T[:,(k+1)%3])
        dist=np.minimum(dist,np.linalg.norm(query-u,axis=1))
    keep=dist<=dist.min()+1.e-10
    angles=np.rad2deg(np.arccos(np.clip(N[keep]@n,-1.,1.)))
    return dict(min_mm=float(dist.min()*W_MM),nearest_faces=np.flatnonzero(keep).tolist(),
                angle_range_deg=[float(angles.min()),float(angles.max())])


def nearest_mesh(d,side):
    # For disjoint compact triangles the closest features are
    # vertex/face or edge/edge (including endpoints).
    tool=tool_faces(d,side)
    food=d.faces
    I,J=near_pairs(tool,food,np.full(3,H))
    A=tool[I]; B=food[J]
    choices=[]
    def add(p,q,valid):
        ds=np.where(valid,np.linalg.norm(p-q,axis=1),np.inf)
        k=int(ds.argmin())
        choices.append((float(ds[k]),k,p[k],q[k]))
    all_ok=np.ones(len(I),bool)
    for i in range(3):
        x=A[:,i]; y=B[:,i]
        q,ok=project(x,B)
        add(x,q,ok)
        q,ok=project(y,A)
        add(q,y,ok)
        for j in range(3):
            v=B[:,j]
            u=A[:,j]
            add(x,pt_edge(x,v,B[:,(j+1)%3]),all_ok)
            add(pt_edge(y,u,A[:,(j+1)%3]),y,all_ok)
            a=A[:,(i+1)%3]-x; b=B[:,(j+1)%3]-v; r=v-x
            cross=np.cross(a,b)
            det=(cross*cross).sum(1)
            large=det>1.e-22*(a*a).sum(1)*(b*b).sum(1)
            inv=np.ones_like(det)
            inv[large]=1./det[large]
            s=(np.cross(r,b)*cross).sum(1)*inv
            t=(np.cross(r,a)*cross).sum(1)*inv
            valid=large&(s>=0.)&(s<=1.)&(t>=0.)&(t<=1.)
            add(x+s[:,None]*a,v+t[:,None]*b,valid)
    gap,k,p,q=min(choices,key=lambda r:r[0])
    assert 0.<gap<H
    n=normalized(q-p)
    tool_N,_=surface(tool)
    f=near_point(p,food,d.normals,-n)
    g=near_point(q,tool,tool_N,n)
    assert abs(f['min_mm']-gap*W_MM)<1.e-6 and abs(g['min_mm']-gap*W_MM)<1.e-6
    return dict(side=side,mm=gap*W_MM,pair_count=len(I),tool_face=int(I[k]),food_face=int(J[k]),
                tool_position_W=p.tolist(),food_position_W=q.tolist(),food_surface=f,tool_surface=g,
                observed=bool(d.observed[J[k]]),bottom=bool(d.bottom[J[k]]))


def active_witness(d,epsilon):
    p,n=(np.vstack(v) for v in zip(*d.original))
    side=np.repeat(np.arange(2),[len(q) for q,_ in d.original])
    e=d.axis[side]
    base=len(p)*RAYS
    shift=np.repeat(e,RAYS,axis=0)
    twist=np.vstack([np.zeros_like(d.G[:3]),np.cross(shift,d.G[:3].T).T])
    G=np.hstack([d.G+epsilon*twist,d.G-epsilon*twist])
    demand=d.D[d.worst]
    sol=linprog(np.ones(G.shape[1]),A_eq=G*SCALE[:,None],b_eq=demand*SCALE,method='highs-ds',
                options=dict(threads=1,presolve=False,primal_feasibility_tolerance=1.e-9,
                             dual_feasibility_tolerance=1.e-9))
    assert sol.success and np.max(abs(G@sol.x-demand))<1.e-8 and sol.x.min()>=-1.e-9
    rows=[]
    for u in np.flatnonzero(sol.x>1.e-8):
        point=(u%base)//RAYS
        j=int(side[point])
        direction=1 if u<base else -1
        x=p[point]+direction*epsilon*e[point]
        inward=n[point]
        surf=tool_faces(d,j)
        N,_=surface(surf)
        rod_gap=float(clearance(x[None],d.rods)[j,0])
        radial=float((x-d.rods[j,0])@e[point])
        assert np.max(abs(np.cross(x-d.C,G[:3,u])-G[3:,u]))<1.e-9
        rows.append(dict(side=j,normal_load_mg=float(sol.x[u]),id=int(u),s_mm=radial*W_MM,
                         tool_gap_analytic_mm=rod_gap*W_MM,tool_distance=near_point(x,surf,N,inward),
                         food_distance=near_point(x,d.faces,d.normals,-inward),
                         position_W=x.tolist(),normal=inward.tolist(),traction=G[:3,u].tolist()))
    assert abs(sum(z['normal_load_mg'] for z in rows)-sol.fun)<1.e-6
    return dict(frame=30+d.worst,additional_axial_W=epsilon,normal_mg=float(sol.fun),active=rows)


def solve(d,out):
    # Disjointness is independently verified in the zero-clearance polygonal cover.
    for folder,key in [('cover_a','covers.json'),('bound_b','line.json')]:
        parent=OUT/folder
        assert read(parent/'done.json')['outputs'][key]==sha(parent/key)
        assert read(parent/'start.json')['sha256']=={k:sha(OUT.parents[2]/k) for k in
                read(parent/'start.json')['sha256']}
    first=read(OUT/'cover_a/covers.json')[0]
    assert first['start']==first['end']==0. and first['h_W']==0. and first['points']==[0,0]
    pairs=[nearest_mesh(d,j) for j in (0,1)]
    save(out/'distance.json',pairs)
    print('true nearest gap mm',[q['mm'] for q in pairs])
    h=read(OUT/'bound_b/line.json')['length_bracket_W'][1]
    orig=active_witness(d,0.)
    extension=active_witness(d,h)
    assert abs(orig['normal_mg']-d.meta['peak_required_normal_mg'])<1.e-6 and extension['normal_mg']<=5.+1.e-6
    save(out/'active.json',dict(actual_band=orig,hypothetical_extension=extension))
    for q in (orig,extension):
        print('force',q['normal_mg'])
        for r in q['active']:
            print(r['side'],np.round([r['normal_load_mg'],r['s_mm'],r['tool_gap_analytic_mm'],
                 r['tool_distance']['min_mm'],r['food_distance']['min_mm'],
                 r['food_distance']['angle_range_deg'][0]],4))


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],solve)

