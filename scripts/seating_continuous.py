"""Bound vertical neighbour-column clearance during every time interval of a rigid lift.

For a monotone lift, slide and rotation, enclose a moving triangle in its
midpoint triangle plus a box. Intersect the midpoint triangle with each
column expanded horizontally by this box, subtract the vertical padding,
and bisect whenever this lower bound cannot certify the required clearance.
This tests a continuous time variable in the same discrete column model.
"""
from seating_diagnose import T, OUT, sys, np, read, save, load, sha, apply, unit
from seating_sweep import column_gap, neighbour_points, reach_points
from foodstateedit.utensils.wrist_lift import smooth, lift_basis
from foodstateedit.utensils.vertical_clearance import vertex_face
from numba import njit
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from ray_lift import curve


@njit(cache=True,boundscheck=True)
def clip(V, W, n, j, s, edge):
    assert 0 <= n <= 7
    m = 0
    for k in range(n):
        # Only the first n slots of each clipping buffer are live vertices.
        a, b = V[(k-1) % n], V[k]
        da, db = s*(a[j]-edge), s*(b[j]-edge)
        if (da >= 0.) != (db >= 0.):
            step = da/(da-db)
            for i in range(3):
                W[m,i] = a[i]+step*(b[i]-a[i])
            m += 1
        if db >= 0.:
            for i in range(3):
                W[m,i] = b[i]
            m += 1
    assert m <= 7
    return m


@njit(cache=True)
def lower(qx, q, v, faces, dx, dz, cap):
    """Return min(cap, lower bound). q ordered by x. Coordinates are in plate widths."""
    hmax = q[:,2].max()
    res = cap
    A = np.empty((9,3))
    B = np.empty((9,3))
    for i,j,k in faces:
        a,b,c = v[i],v[j],v[k]
        z = min(a[2],b[2],c[2])-dz
        if z-hmax >= res:
            continue
        lo,hi = min(a[0],b[0],c[0])-dx, max(a[0],b[0],c[0])+dx
        bot,top = min(a[1],b[1],c[1])-dx, max(a[1],b[1],c[1])+dx
        # Include exact-boundary ties under roundoff.
        L = np.searchsorted(qx,lo-1.e-12)
        R = np.searchsorted(qx,hi+1.e-12)
        for t in range(L,R):
            p = q[t]
            if p[1] < bot or p[1] > top or z-p[2] >= res:
                continue
            for r in range(3):
                A[0,r],A[1,r],A[2,r] = a[r],b[r],c[r]
            n = clip(A, B, 3, 0,  1., p[0]-dx)
            n = clip(B, A, n, 0, -1., p[0]+dx)
            n = clip(A, B, n, 1,  1., p[1]-dx)
            n = clip(B, A, n, 1, -1., p[1]+dx)
            for t2 in range(n):
                res = min(res, A[t2,2]-p[2]-dz)
    return res


def check_clip(dest):
    """Compare the polygon clipping minimum against a barycentric LP, including vertical faces."""
    rng = np.random.default_rng(18441)
    faces = np.array([[0,1,2]])
    err = []
    for i in range(120):
        v = rng.uniform(-.5,.5,size=(3,3))
        if i % 5 == 0:
            v[:,0] = v[0,0]
        q = rng.uniform(-.5,.5,size=(1,3))
        if i % 2 == 0:
            q[0,:2] = rng.dirichlet(np.ones(3)) @ v[:,:2]
        dx,dz = rng.uniform(1.e-5,.15,size=2)
        z = lower(q[:,0].copy(),q,v,faces,dx,dz,1.5)
        rows = np.vstack([v[:,:2].T,-v[:,:2].T])
        rhs = np.r_[q[0,:2],-q[0,:2]]+dx
        sol = linprog(v[:,2],A_ub=rows,b_ub=rhs,A_eq=np.ones((1,3)),b_eq=[1.],
                      method='highs-ds',options=dict(threads=1,primal_feasibility_tolerance=1.e-9))
        assert sol.status in (0,2),sol.message
        if sol.status == 2:
            assert z == 1.5
        else:
            err.append(abs(z - (sol.fun-q[0,2]-dz)))
    assert 60 <= len(err) < 120 and max(err) < 1.e-10
    save(dest/'clip_checks.json',dict(seed=18441,checked=120,vertical=24,
                                       feasible=len(err),max_error_W=float(max(err))))


def exact_witness(v, faces, q, gap):
    """Check the upper-bound witness without a barycentric edge tolerance."""
    z,x,y = vertex_face(q,v,faces,1.)
    assert abs(z+gap) < 1e-10
    xy = np.array([x,y])
    ids = np.flatnonzero((q[:,0] == x) & (q[:,1] == y))
    assert len(ids) == 1
    p = q[ids[0]]
    tri = v[faces]
    mask = np.all((tri[:,:,:2].min(1) <= xy) & (tri[:,:,:2].max(1) >= xy), axis=1)
    hits = []
    for idx in np.flatnonzero(mask):
        a = tri[idx]
        matrix = np.vstack([a[:,:2].T,np.ones(3)])
        if abs(np.linalg.det(matrix)) < 1e-16:
            continue
        bary = np.linalg.solve(matrix, np.r_[xy,1.])
        if bary.min() >= 0.:
            hits.append((float(bary @ a[:,2]-p[2]), int(idx), bary))
    assert hits
    height, index, bary = min(hits,key=lambda r:r[0])
    assert abs(height-gap) < 1.e-10
    assert np.max(abs(bary @ tri[index,:,:2]-xy)) < 1.e-12
    return dict(column_W=p.tolist(), triangle=index, coordinates=bary.tolist(),
                vertices_W=tri[index].tolist(), evaluated_gap_W=height)


def bound(run, sid, dest):
    dest.mkdir(parents=True)
    check_clip(dest)
    src = T/'click/inputs'/sid
    folder = OUT/run/(sid+'_spoon')
    stamp = read(folder/'validated.json')
    assert stamp['motion_sha256'] == sha(folder/'motion.npz')
    assert stamp['input_sha256'] == {p:sha(src/p) for p in ('scene.npz','surface.npz')}
    motion, x, food = load(folder/'motion.npz'), load(src/'scene.npz'), load(src/'surface.npz')
    record = read(folder/'withdraw.json')
    W,n,O = float(x['W']), x['plate'][:3,2], x['plate'][:3,3]
    ex = unit(np.array([1.,0.,0.])-n[0]*n)
    U = np.column_stack([ex, np.cross(ex,n), n])
    assert np.max(abs(U.T@U - np.eye(3))) < 1.e-11
    K = np.diag([5/3,5/3,1.]) @ x['K']
    assert np.array_equal(K[2], [0.,0.,1.])
    cam = dict(kind='spoon', axes=U, origin=O, K=K, W=W, food=food)
    Q = neighbour_points(cam, dict(state=dict(intrinsics=x['K'],original_depth=x['depth']),
                                    distance_to_other=x['distance']))
    Q = Q[np.argsort(Q[:,0])]
    qx = Q[:,0].copy()
    assert len(Q) == read(folder/'full_sweep.json')['neighbours']
    assert np.isfinite(Q).all() and np.max(abs(Q)) < 10.
    tool = dict(vertices=motion['tool_vertices'][30],faces=motion['tool_faces'])
    assert np.all(motion['tool_vertices'][30:] == tool['vertices'])
    path = curve(cam,motion,record)
    P,M,X = path(np.array([0.,1.]), np.zeros(3))
    arm = reach_points('spoon',tool,W)
    vertical = (X[1]-X[0])@n/W
    side = np.linalg.norm((X[1]-X[0]) @ U[:,:2])/W
    spin = Rotation.from_matrix(P[1,:3,:3] @ P[0,:3,:3].T).magnitude()
    assert vertical > 0. and side > 0. and 0. < spin < np.pi
    sources = [tool['vertices'], food['vertices_source']]
    faces = [tool['faces'], food['faces']]
    radii = [float(np.linalg.norm(apply(L,v)-X[0],axis=1).max()/W)
             for L,v in zip((P[0],M[0]),sources,strict=True)]
    assert max(np.linalg.norm(apply(P[0],arm)-X[0],axis=1))/W <= radii[0] + 1e-11
    # For every coordinate progress s + q k, k'/s' in [-81/16, 81/8].
    # Non-negative progress derivative lets the two endpoints bound every time.
    coeff = np.array(record['offsets'])
    assert coeff.shape == (3,) and np.min(coeff) >= -8/81 and np.max(coeff) <= 16/81
    # Sorted columns reproduce the nominal samples before starting subdivision.
    prior = []
    for file in ('full_sweep.json','lift_close_approach.json'):
        sweep = read(folder/file)
        for t,row in zip(sweep['t12'],sweep['samples'],strict=True):
            for obj,r in enumerate(row[:2]):
                if 15. <= t <= 30. and r is not None:
                    prior.append((r,(t-15.)/15.,obj))
    best = min(prior)
    def at(u):
        P1,M1,_ = path(np.array([u]),np.zeros(3))
        camera = [apply(L[0],v)/W for L,v in zip((P1,M1),sources,strict=True)]
        local = [(v-O/W)@U for v in camera]
        work = [apply(P1[0],arm)/W,camera[1]]
        return local,work
    witness = at(best[1])[0][best[2]]
    assert abs(column_gap(Q,witness,faces[best[2]])-best[0]) < 1.e-9
    assert abs(lower(qx,Q,witness,faces[best[2]],0.,0.,1.)-best[0]) < 1.e-9
    assert best[0] > .0005
    print('starting upper bound W',best,flush=True)
    # Written as inward-facing planes through the camera center. Physical units W.
    planes = np.array([K[2], K[0]-17*K[2], K[1]-17*K[2],
                      (640-17)*K[2]-K[0], (480-17)*K[2]-K[1]])
    planes = unit(planes)
    pnorm = np.c_[np.linalg.norm(planes @ U[:,:2],axis=1), np.abs(planes @ n)]
    stack, done = [(0.,1.,0)], []
    pad = 1.e-9
    tol = 1.e-6
    while stack:
        start, stop, depth = stack.pop()
        mid = .5*(start+stop)
        times = np.array([start,mid,stop])
        phases = smooth(times)[:,None] + lift_basis(times)[:,None] * coeff
        assert np.diff(phases,axis=0).min() > -1e-10
        rise,slide,turn = np.max(np.abs(phases - phases[1]),axis=0)
        local, work = at(mid)
        bounds = []
        accept = True
        for idx in range(2):
            # Euclidean displacement under rotation is no greater than radius
            # times angular travel. It bounds both normal and in-plane motion.
            radial = radii[idx]*spin*turn
            dx = side*slide + radial + pad
            dz = vertical*rise + radial + pad
            floor = local[idx][:,2].min()-dz
            screen = (work[idx] @ planes.T - pnorm @ [dx,dz]).min()
            assert np.isfinite(floor) and np.isfinite(screen)
            lo = lower(qx, Q, local[idx], faces[idx], dx, dz, best[0])
            assert np.isfinite(lo)
            if lo < best[0]-tol or lo <= .0005 or min(floor,screen) <= 0.:
                accept = False
                gap = column_gap(Q, local[idx], faces[idx])
                assert gap > lo - 1.e-8
                if gap < best[0]:
                    best = (float(gap),mid,idx)
            bounds.append([float(x) for x in (dx,dz,lo,floor,screen)])
        if accept:
            done.append(dict(t=[start,stop],depth=depth, spoon=bounds[0],food=bounds[1]))
        elif depth >= 32 or best[0] <= .0005 or len(done) > 4096:
            save(dest/'unresolved.json',dict(t=[start,stop],depth=depth,best=best,bounds=bounds,
                                             closed_intervals=len(done)))
            raise AssertionError(('continuous clearance unresolved or below threshold',depth,best,bounds))
        else:
            stack.extend([(mid,stop,depth+1),(start,mid,depth+1)])
    spans = np.array([r['t'] for r in done])
    assert spans[0,0] == 0. and spans[-1,1] == 1. and (spans[:,1] > spans[:,0]).all()
    assert np.array_equal(spans[:-1,1], spans[1:,0])
    margin,plate,view = np.array([r[k][2:] for r in done for k in ('spoon','food')]).min(0)
    assert .0005 < margin <= best[0]+pad and best[0]-margin <= tol+pad
    assert plate > 0. and view > 0.
    upper = exact_witness(at(best[1])[0][best[2]],faces[best[2]],Q,best[0])
    saved = dict(motion_sha256=stamp['motion_sha256'], withdraw_sha256=sha(folder/'withdraw.json'),
                 neighbours=len(Q), progress_coefficients=coeff.tolist(), frustum_margin_px=17,
                 clearance_W=[float(margin),best[0]], initial_sample_min_W=min(prior)[0],
                 upper_witness_frame=30.+30.*best[1], object=('spoon','food')[best[2]],
                 min_plate_lower_W=float(plate), min_frustum_plane_lower_W=float(view),
                 interval_count=len(done), max_depth=max(d['depth'] for d in done),
                 pad_W=pad, tolerance_W=tol, time='Normalized t=(frame-30)/30 on [30,60]. Held through 64.',
                 method='Midpoint triangle, per-coordinate horizontal and vertical motion bounds, '
                        'continuous spline time. Numerical enclosure in discrete neighbour columns.',
                 fields=['horizontal_halfwidth_W','vertical_halfwidth_W','column_gap_lower_W',
                         'plate_gap_lower_W','frustum_plane_distance_lower_W'])
    print('continuous lift',run,sid,saved,flush=True)
    save(dest/'bound.json',dict(saved, intervals=done, upper_witness=upper))


if __name__ == '__main__':
    assert len(sys.argv) == 4 and all(x.isalnum() for x in sys.argv[1:])
    label,case,tag = sys.argv[1:]
    bound(label,case,OUT/tag/(case+'_spoon'))
