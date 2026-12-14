"""Keep each observed endpoint. Carve only the portion proved occupied by the original solid."""
from overhang_geometry import (Scene, OUT, Path, np, linprog, vertical_lines, save, digest, sys, json)
from overhang_vertical import squared_distance
from scipy.spatial.transform import Rotation

SCALE = .1
OPTS = dict(threads=1, primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9)


def contact_system(a):
    Q,V,F = a.Q,a.V,a.food['faces']
    lo,hi,cross,amb = vertical_lines(Q,V,F)
    assert not amb.any() and (cross%2==0).all()
    bad = np.flatnonzero(lo-Q[:,2]<0.)
    assert np.all(Q[bad,2]>hi[bad])
    tri = V[F]
    A,B,C = tri.transpose(1,0,2)
    N = np.cross(B-A,C-A)
    N /= np.linalg.norm(N,axis=1)[:,None]
    def area(x,y):
        return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    u,v = B-A,C-A
    det = area(u,v)
    assert np.min(abs(det))>1.e-16
    pivot = np.r_[a.c[:2],0.]
    contacts = []
    def add(label,p,n,**meta):
        row = np.r_[n,np.cross(p-pivot,n)/SCALE]
        contacts.append(dict(label=label, point_W=p.tolist(),normal=n.tolist(),row=row.tolist(),**meta))
    intervals = []
    for i in bad:
        delta = Q[i]-A
        s,t = area(delta,v)/det,area(u,delta)/det
        valid = np.flatnonzero((s>=0)&(t>=0)&(s+t<=1))
        z = A[:,2]+s*u[:,2]+t*v[:,2]
        ids = valid[np.argsort(z[valid])]
        # These inputs have a single connected interval on each conflicting line.
        assert len(ids)==2 and abs(z[ids[-1]]-hi[i])<1.e-10 and abs(z[ids[0]]-lo[i])<1.e-10
        intervals.append(dict(column=int(i), measured_top_W=Q[i,2], cut_W=[max(0.,lo[i]),hi[i]]))
        for j,m in enumerate(ids):
            if z[m]<1e-10:
                assert j==0 and abs(z[m])<1.e-10
                continue
            normal = N[m]*np.sign(N[m,2])*(1 if j else -1)
            bary = np.array([1.-s[m]-t[m],s[m],t[m]])
            p = np.r_[Q[i,:2],z[m]]
            assert bary.min()>1e-8 and np.linalg.norm(bary@tri[m]-p)<1e-10
            add('upper' if j else 'lower',p,normal,column=int(i),face=int(m),bary=bary.tolist())
    for i in a.silhouette.vertices:
        add('floor',a.base[i],np.array([0.,0.,-1.]),foot_index=int(i))
    return pivot,contacts,intervals


def lock(a,pivot,contacts):
    """A positive spanning set of 7 normals in twist coordinates excludes a punctured neighbourhood."""
    ids = np.array([i for i,row in enumerate(contacts) if row['label']!='lower'])
    D = np.array([contacts[i]['row'] for i in ids])
    x = np.array([contacts[i]['point_W'] for i in ids])
    radius = np.linalg.norm(x-pivot,axis=1)
    dist = np.full(len(D),np.inf)
    for j,i in enumerate(ids):
        c = contacts[i]
        if c['label']=='upper':
            other = np.delete(a.food['faces'],c['face'],axis=0)
            dist[j] = np.sqrt(squared_distance(x[j],a.V,other))
    # The contact must remain in a neighbourhood containing only this one face.
    local = dist/np.sqrt(1.+(radius/SCALE)**2)
    rng = np.random.default_rng(12)
    best = 0.
    for _ in range(12):
        cost = (.7+rng.random(len(D)))/(local+1e-9)
        sol = linprog(cost,A_eq=np.vstack([D.T,np.ones(len(D))]),b_eq=np.r_[np.zeros(6),1.],
                      method='highs-ds',options=OPTS)
        assert sol.success,sol.message
        k = np.flatnonzero(sol.x>1e-9)
        A = D[k]
        assert len(k)==7 and np.linalg.matrix_rank(A)==6
        w = np.linalg.solve(np.vstack([A.T,np.ones(7)]),np.r_[np.zeros(6),1.])
        assert w.min()>1.e-9 and np.linalg.norm(w@A)<1.e-10 and abs(w.sum()-1.)<1.e-10
        # The origin is strictly inside the simplex. Measure its distance to every facet.
        dual = np.stack([np.linalg.solve(np.delete(A,i,axis=0),np.ones(6)) for i in range(7)])
        assert np.max(A@dual.T)<1.+1.e-9 and np.max(np.diag(A@dual.T))<0.
        margin = 1./np.linalg.norm(dual,axis=1).max()
        remainder = radius[k].max()/(2*SCALE**2)+1./(2*SCALE)
        value = min(local[k].min(),margin/remainder)
        if value>best:
            best = value
            result = dict(rows=ids[k].tolist(),positive_weights=w.tolist(), residual=float(np.linalg.norm(w@A)),
                          simplex_facet_planes=dual.tolist(), inradius=margin, quadratic_bound=remainder,
                          other_face_distance_W=[float(v) if np.isfinite(v) else None for v in dist[k]],
                          max_local_norm=float(local[k].min()), excluded_norm_below=float(.99*best))
    assert best>0.
    return result


def clipped_overlap(a,intervals,X):
    """Test the retained intervals, including all portions below each original cut."""
    F,Q = a.food['faces'],a.Q
    tri = X[F]
    A,B,C = tri.transpose(1,0,2)
    u,v = B-A,C-A
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    assert np.min(abs(det))>1.e-16
    lo,hi = X[:,:2].min(0),X[:,:2].max(0)
    near = np.flatnonzero(np.all((Q[:,:2]>=lo)&(Q[:,:2]<=hi),axis=1))
    cuts = {row['column']:row['cut_W'] for row in intervals}
    worst,colliding,inside = 0.,0,0
    for i in near:
        dx,dy = (Q[i]-A)[:,:2].T
        s,t = (dx*v[:,1]-dy*v[:,0])/det,(u[:,0]*dy-u[:,1]*dx)/det
        bary = np.minimum(np.minimum(s,t),1.-s-t)
        ids = np.flatnonzero(bary>=0)
        assert len(ids)%2==0 and np.all(bary[ids]>1.e-10)
        if len(ids)==0:
            continue
        z = np.sort(A[ids,2]+s[ids]*u[ids,2]+t[ids]*v[ids,2])
        q = Q[i,2]
        pieces = [(0.,q)]
        if i in cuts:
            lower,upper = cuts[i]
            pieces = [(0.,lower),(upper,q)]
        both = max(min(b,d)-max(a0,c) for a0,b in pieces for c,d in z.reshape(-1,2))
        worst = max(worst,both)
        colliding += int(both>1.e-9)
        inside += int((z<q).sum()%2)
    return dict(positive_overlap=colliding,max_segment_overlap_W=float(worst),endpoint_inside=inside,
                food_min_plate_W=float(X[:,2].min()))


def least_invasion(a,pivot,contacts,intervals):
    """This minimax violation is diagnostic only. The plate remains a hard constraint."""
    A = np.array([row['row'] for row in contacts])
    plate = np.array([row['label']=='floor' for row in contacts])
    E = np.c_[A,plate.astype(float)-1.]
    schemes = {}
    for n,label in [(2,'planar'),(3,'translation'),(6,'rigid')]:
        values = []
        for i in range(n):
            for sign in (-1.,1.):
                bounds = [(-1.,1.)]*n+[(0.,0.)]*(6-n)+[(0.,None)]
                bounds[i] = (sign,sign)
                sol = linprog(np.r_[np.zeros(6),1.],A_ub=E,b_ub=np.zeros(len(E)),
                              bounds=bounds,method='highs-ds',options=OPTS)
                assert sol.status in (0,2),sol.message
                trial = dict(axis=i,sign=sign,plate_feasible=bool(sol.success))
                if sol.success:
                    assert np.max(E@sol.x)<1.e-8 and sol.fun>1.e-8
                    trial.update(twist=sol.x[:6].tolist(), minimum_peak=float(sol.fun))
                values.append(trial)
        choice = min((x for x in values if x['plate_feasible']),key=lambda r:r['minimum_peak'])
        u = np.array(choice['twist'])
        tests = []
        for d in (1.e-5,1.e-4,.0005,.001,.005,.010,.025):
            R = Rotation.from_rotvec(d*u[3:]/SCALE).as_matrix()
            X = (a.V-pivot)@R.T+pivot+d*u[:3]
            rise = max(0.,-X[:,2].min())
            X[:,2] += rise
            tests.append(dict(delta_W=d,plate_correction_W=float(rise),**clipped_overlap(a,intervals,X)))
        schemes[label] = dict(optimum=choice,axes=values,finite_trials=tests)
    return schemes


def run(a,source):
    pivot,c,intervals = contact_system(a)
    initial = clipped_overlap(a,intervals,a.V)
    assert initial['positive_overlap']==0 and initial['endpoint_inside']==0
    proof = lock(a,pivot,c)
    best = least_invasion(a,pivot,c,intervals)
    old = json.loads(source.read_text(encoding='utf8'))
    assert old['input_sha256']==a.keys
    example = old['rejected_examples']['framed_clear_endpoint_screen']
    M = np.array(example['material_pose'])
    X = (a.food['vertices_source']@M[:3,:3].T+M[:3,3]-a.o)@a.U/a.W
    end = clipped_overlap(a,intervals,X)
    print('labels',[(label,sum(z['label']==label for z in c)) for label in ('upper','lower','floor')],flush=True)
    print('lock',proof['rows'],proof['positive_weights'],proof['inradius'],proof['excluded_norm_below'],flush=True)
    print('static',end,flush=True)
    for k,z in best.items():
        print(k,z['optimum'],z['finite_trials'][3],flush=True)
    return dict(name=a.name,source_sha256=a.keys,prior_static_sha256=digest(source),
                status='rejected before loading',pivot_plate_W=pivot.tolist(),rotation_scale=SCALE,
                original_column_count=len(a.Q),clipped=intervals,initial=initial,contacts=c,proof=proof,
                least_violation=best,rejected_static=end,
                files={k:digest(Path(__file__).with_name(k)) for k in
                       ('overhang_geometry.py','overhang_vertical.py','overhang_escape.py')})


if __name__=='__main__':
    assert len(sys.argv)==3 and all(k.isalnum() for k in sys.argv[1:])
    dest = OUT/sys.argv[2]
    dest.mkdir(parents=True)
    save(dest/'lock.json',run(Scene('s08'),OUT/sys.argv[1]/'s08.json'))
