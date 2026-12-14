"""Rim bridge at a static seat. An isolated equilibrium cannot certify acquisition."""
from overhang_geometry import (Scene, NAMES, OUT, digest, save, Path, sys, np, njit, RADII,
                                tool_axes, pose, project, ellipse_excess, vertex_face, vertical_lines,
                                linprog, ConvexHull)
from foodstateedit.utensils.camera_carry import reach_points, minimum_margin
from foodstateedit.utensils.support_wrench import force_cone
from foodstateedit.utensils.vertical_clearance import edges, max_raise

HEADINGS = np.arange(-54,61,6)
PITCHES = (0,4,7,11,15,19)
DX = np.arange(-22,23)*.005
DY = np.arange(-15,16)*.005
SHIFTS = np.stack(np.meshgrid(DX,DY),axis=-1).reshape(-1,2)
RIM, GUARD, MU = .031, .002, .4


def ridge(mesh):
    """The true 48 coplanar top edges and both adjoining face normals per edge."""
    v,F = mesh['vertices'],mesh['faces']
    assert v.shape==(1234,3) and F.shape==(2460,3)
    assert F[:2016].max()==1009 and F[2016:].min()==1010 and v[1010:,0].max()<=-.115
    rim = np.flatnonzero(abs(v[:1010,2]-RIM)<1e-12)
    assert len(rim)==48 and np.allclose(np.linalg.norm(v[rim,:2]/RADII,axis=1),1.)
    assert v[:1010,2].max()==RIM
    ids = np.c_[rim,np.roll(rim,-1)]
    facet = np.stack([np.flatnonzero((F==a).any(1)&(F==b).any(1)) for a,b in ids])
    assert facet.shape==(48,2)
    tri = v[F[facet]]
    n = np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0])
    n /= np.linalg.norm(n,axis=-1,keepdims=True)
    weights = np.linalg.pinv(n.transpose(0,2,1)) @ np.array([0.,0.,1.])
    assert weights.min()>0. and np.max(abs((weights[:,:,None]*n).sum(1)-[0,0,1]))<1.e-12
    return v[ids].mean(1),facet,n,weights


@njit
def touching(mid,shifts,outline):
    """Even-odd polygon inclusion. Keep a guard to the boundary of the actual nonconvex bottom."""
    keep = np.zeros((len(shifts),len(mid)),np.bool_)
    for j in range(len(shifts)):
        for i in range(len(mid)):
            x,y = mid[i,:2]-shifts[j]
            inside = False
            for e in outline:
                ax,ay = e[0]
                bx,by = e[1]
                dx,dy = bx-ax,by-ay
                t = min(1.,max(0.,((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy)))
                if (x-ax-t*dx)**2+(y-ay-t*dy)**2 < GUARD**2:
                    inside = False
                    break
                if (ay>y)!=(by>y) and x<ax+(y-ay)*dx/dy:
                    inside = not inside
            keep[j,i] = inside
    return keep


@njit
def triangles(mid, keep, line):
    """Maximise minimum signed distance from the load line to a triangle of actual rim contacts."""
    out = np.zeros(len(line))
    ids = np.full((len(line),3),-1,np.int64)
    for k in range(len(line)):
        x,y = line[k]
        selected = np.flatnonzero(keep[k])
        for j,a in enumerate(selected):
            for l in range(j+1,len(selected)):
                b = selected[l]
                dx,dy = mid[b,0]-mid[a,0],mid[b,1]-mid[a,1]
                e = (dx*(y-mid[a,1])-dy*(x-mid[a,0]))/np.hypot(dx,dy)
                if e<=out[k]:
                    continue
                for m in range(l+1,len(selected)):
                    c = selected[m]
                    dx,dy = mid[c,0]-mid[b,0],mid[c,1]-mid[b,1]
                    f = (dx*(y-mid[b,1])-dy*(x-mid[b,0]))/np.hypot(dx,dy)
                    dx,dy = mid[a,0]-mid[c,0],mid[a,1]-mid[c,1]
                    g = (dx*(y-mid[c,1])-dy*(x-mid[c,0]))/np.hypot(dx,dy)
                    if min(e,f,g)>out[k]:
                        out[k] = min(e,f,g)
                        ids[k,0],ids[k,1],ids[k,2] = a,b,c
    return out, ids


@njit
def steel_gaps(Q, V, F, offsets):
    """Exact point-column gap over the entire shell for a batch of planar translations."""
    # Spatial bins only rule out points outside a triangle's projected bounding box.
    x0,y0 = Q[:,0].min(),Q[:,1].min()
    cell = .005
    nx = 1+int((Q[:,0].max()-x0)/cell)
    ny = 1+int((Q[:,1].max()-y0)/cell)
    head = np.full((ny,nx),-1,np.int64)
    links = np.full(len(Q),-1,np.int64)
    for i in range(len(Q)):
        ix,iy = int((Q[i,0]-x0)/cell),int((Q[i,1]-y0)/cell)
        links[i] = head[iy,ix]
        head[iy,ix] = i
    gap = np.full(len(offsets),np.inf)
    for face in F:
        a,b,c = V[face]
        u,v = b[0]-a[0],b[1]-a[1]
        p,q = c[0]-a[0],c[1]-a[1]
        det = u*q-v*p
        if abs(det)<1.e-16:
            continue
        l,r = min(a[0],b[0],c[0]),max(a[0],b[0],c[0])
        b0,b1 = min(a[1],b[1],c[1]),max(a[1],b[1],c[1])
        for j in range(len(offsets)):
            x,y = offsets[j]
            ix0 = max(0,int((l+x-x0)/cell))
            ix1 = min(nx-1,int((r+x-x0)/cell))
            iy0 = max(0,int((b0+y-y0)/cell))
            iy1 = min(ny-1,int((b1+y-y0)/cell))
            for iy in range(iy0,iy1+1):
                for ix in range(ix0,ix1+1):
                    i = head[iy,ix]
                    while i>=0:
                        dx,dy = Q[i,0]-x-a[0],Q[i,1]-y-a[1]
                        s,t = (dx*q-dy*p)/det,(dy*u-dx*v)/det
                        if min(s,t,1.-s-t)>=-1.e-9:
                            h = a[2]+(b[2]-a[2])*s+(c[2]-a[2])*t
                            gap[j] = min(gap[j],h-Q[i,2])
                        i = links[i]
    return gap


@njit
def endpoint_counts(Q, V, F, heights):
    """Check measured endpoints only, independently from full-column interference."""
    parity = np.zeros((len(heights),len(Q)),np.bool_)
    ambiguous = np.zeros_like(parity)
    for face in F:
        a,b,c = V[face]
        u,v = b[0]-a[0],b[1]-a[1]
        p,q = c[0]-a[0],c[1]-a[1]
        det = u*q-v*p
        if abs(det)<1e-16:
            continue
        l,r = min(a[0],b[0],c[0]),max(a[0],b[0],c[0])
        b0,b1 = min(a[1],b[1],c[1]),max(a[1],b[1],c[1])
        for i in range(len(Q)):
            x,y,z = Q[i]
            if not (l<=x<=r and b0<=y<=b1):
                continue
            dx,dy = x-a[0],y-a[1]
            s,t = (dx*q-dy*p)/det,(dy*u-dx*v)/det
            m = min(s,t,1.-s-t)
            if m < -1.e-9:
                continue
            free = z-a[2]-(b[2]-a[2])*s-(c[2]-a[2])*t
            for j in range(len(heights)):
                if free>heights[j]:
                    parity[j,i] = not parity[j,i]
                if m<1.e-9 or abs(free-heights[j])<1.e-9:
                    ambiguous[j,i] = True
    return (parity&~ambiguous).sum(1),ambiguous.sum(1)


def signed_gap(Q,V,F):
    lo,hi = V[:,:2].min(0),V[:,:2].max(0)
    near = np.all((Q[:,:2]>=lo)&(Q[:,:2]<=hi),1)
    return -vertex_face(Q[near],V,F,1.)[0]


def force_witness(points,normals,C,up):
    line = C[:2]-(C[2]-RIM)*up[:2]/up[2]
    bary = np.linalg.solve(np.vstack([points[:,:2].T,np.ones(3)]), np.r_[line,1.])
    assert bary.min()>0. and abs(bary.sum()-1.)<1e-12
    # Per-ridge reaction on the flat base. Additional independent decomposition on the two real facets.
    forces = bary[:,None]*up
    assert np.linalg.norm(up[:2])/up[2] < MU
    err = np.r_[forces.sum(0)-up,np.cross(points-C,forces).sum(0)]
    assert np.linalg.norm(err)<1e-10
    contact = np.repeat(points,2,axis=0),normals.reshape(-1,3)
    G = force_cone([contact],C,MU,count=12)
    assert G.shape==(6,72)
    A = np.zeros((9,72))
    for i in range(3):
        A[3*i:3*i+3,24*i:24*i+24] = G[:3,24*i:24*i+24]
    result = linprog(np.ones(72),A_eq=A,b_eq=forces.ravel(),method='highs-ds',
                     options=dict(threads=1,primal_feasibility_tolerance=1.e-9))
    assert result.success,result.message
    w = result.x
    residual = max(np.max(abs(A@w-forces.ravel())),np.max(abs(G@w-np.r_[up,0.,0.,0.])))
    assert w.min()>=-1.e-9 and residual<1.e-8 and w.sum()<5.
    return dict(line_intersection_W=line.tolist(), com_tool_W=C.tolist(), up_tool=up.tolist(),
                point_reactions_mg=forces.tolist(), fractions=bary.tolist(), flat_base_mu_required=float(np.linalg.norm(up[:2])/up[2]),
                facet_normals=normals.tolist(), ray_count=12, mu=MU, coefficients=w.reshape(3,2,12).tolist(),
                sum_normal_mg=float(w.sum()), max_residual=float(residual))


def placement(a, heading, pitch, at):
    A,R = [tool_axes(a.n,heading,p) for p in (0,pitch)]
    d = np.r_[at, RIM]
    z = .0002-(a.steel['vertices']@(R.T@a.n)).min()
    t = a.B+a.W*(a.n*(z+a.n@(R@d))-R@d)
    P = pose(R,t)
    M = pose(R@A.T,t+a.W*R@d-R@A.T@a.B)
    return P,M


def inspect(a, option, ridge_data):
    heading,pitch,j,g,fg,sg,frame,indices,food_points = option
    at = SHIFTS[j]
    P,M = placement(a,heading,pitch,at)
    R = P[:3,:3]
    L = np.linalg.solve(P,M)
    V = (a.food['vertices_source']@L[:3,:3].T+L[:3,3])/a.W
    v,F = a.steel['vertices'],a.steel['faces']
    assert abs(V[:,2].min()-RIM)<1.e-10
    assert V[:,0].min()-v[1010:,0].max()>GUARD
    def plate(x,S):
        return (x@S[:3,:3].T+S[:3,3]-a.o)@a.U/a.W
    steel = plate(v*a.W,P)
    food = plate(a.food['vertices_source'],M)
    def interval(x,y):
        return bool((np.isposinf(x) and np.isposinf(y)) or (np.isfinite(x) and np.isfinite(y) and abs(x-y)<1.e-8))
    ff = a.food['faces']
    assert interval(signed_gap(a.Q,steel,F),sg) and interval(signed_gap(a.Q,food,ff),fg)
    assert abs(steel[:,2].min()-.0002)<1e-10 and food[:,2].min()>.0005
    gap = max_raise(food,ff,edges(ff),steel,F,edges(F))[0]
    assert abs(gap)<1.e-8
    mids,facets,normals,weights = ridge_data
    pts = mids[indices]
    up = R.T@a.n
    C = np.r_[at,RIM+a.c[2]]
    # The three selected contact sites must touch actual underside triangles in the local frame.
    bottom = ff[a.food['bottom_faces']]
    for p in pts:
        assert abs(vertex_face(p[None],V,bottom,1.)[0])<1.e-10
    force = force_witness(pts,normals[indices],C,up)
    def endpoint_info(verts,faces):
        low,high,cross,grazing = vertical_lines(a.Q,verts,faces)
        return dict(inside=int(((cross%2==1)&~grazing).sum()), ambiguous=int(grazing.sum()),
                    column_conflict=int((low-a.Q[:,2]<=.0005).sum()))
    def nullable(x):
        assert np.isfinite(x) or np.isposinf(x)
        return float(x) if np.isfinite(x) else None
    checked = endpoint_info(food,ff)
    assert checked['inside']==food_points[0] and checked['ambiguous']==food_points[1]
    return dict(heading_deg=int(heading), pitch_deg=int(pitch), base_center_tool_xy_W=at.tolist(),
                utensil_pose=P.tolist(), material_pose=M.tolist(), triangle_margin_W=float(g),
                gravity_load=force, ridge_ids=indices.tolist(), triangles=facets[indices].tolist(),
                points_tool_W=pts.tolist(), vertical_normal_decomposition=weights[indices].tolist(),
                tool_food_max_raise_W=gap, axial_handle_clearance_W=float(V[:,0].min()-v[1010:,0].max()),
                steel_plate_W=float(steel[:,2].min()), food_plate_W=float(food[:,2].min()),
                max_overhang_W=float(ellipse_excess(V[:,:2]).max()), head_frame_px=float(frame),
                food_column_gap_W=nullable(fg), steel_column_gap_W=nullable(sg),
                food_endpoints=checked, steel_endpoints=endpoint_info(steel,F))


def scan(a):
    v,F = a.steel['vertices'],a.steel['faces']
    head = reach_points('spoon',a.steel,1.)
    data = ridge(a.steel)
    mid = data[0]
    h = a.c[2]
    table = []
    best = {}
    for yaw in HEADINGS:
        flat = tool_axes(a.n,yaw,0)
        V = (a.food['vertices_source']-a.B)@flat/a.W
        base = V[len(V)//2:,:2]
        active = touching(mid,SHIFTS,base[a.outline])
        for pitch in PITCHES:
            R = tool_axes(a.n,yaw,pitch)
            up = R.T@a.n
            z = .0002-(v@up).min()
            d = np.c_[SHIFTS,np.full(len(SHIFTS),RIM)]
            height = z+d@up
            tool_offset = (a.B-a.o)@a.U/a.W+height[:,None]*np.array([0.,0.,1.])-d@R.T@a.U
            tool_t = a.o/a.W+tool_offset@a.U.T
            # Use centreline stations on the actual rounded handle.
            ends = np.vstack([[0.,0.,0.],v[1010:].reshape(14,16,3).mean(1)])
            handle = ends@R.T+tool_t[:,None]
            assert handle[:,:,2].min()>0.
            xy = project(handle,a.K)
            p,q = xy[:,:-1],xy[:,1:]
            assert (q[:,:,0]-p[:,:,0]).min()>0
            y = p[:,:,1]+(640.-p[:,:,0])*(q[:,:,1]-p[:,:,1])/(q[:,:,0]-p[:,:,0])
            crossed = (p[:,:,0]<=640.)&(q[:,:,0]>640.)&(y>22.)&(y<458.)
            grip = (xy[:,-1,0]>644.) & crossed.any(1)
            line = SHIFTS-h*up[:2]/up[2]
            m,ids = triangles(mid,active,line)
            guard = SHIFTS[:,0]+V[:,0].min()-v[1010:,0].max()
            support = m>GUARD
            shaft = support & (guard>GUARD)
            plate = shaft & (height+(V@up).min()>.0005)
            rows = np.flatnonzero(plate & grip)
            tally = dict(yaw=int(yaw),pitch=pitch, tested=len(SHIFTS), triangle=int(support.sum()),
                         handle=int(shaft.sum()), off_plate=int(plate.sum()), right_exit=len(rows),
                         in_frame=0, in_frame_and_steel_clear=0, in_frame_and_food_clear=0, all_static=0,
                         in_frame_food_endpoints_clear=0, in_frame_steel_clear_food_endpoints_clear=0)
            table.append(tally)
            if not len(rows):
                continue
            fp = V@R.T@a.U+(a.B-a.o)@a.U/a.W
            food_gap = signed_gap(a.Q,fp,a.food['faces'])+height[rows]
            steel = v@R.T@a.U
            steel[:,2] += z
            tool_gap = steel_gaps(a.Q,steel,F,tool_offset[rows,:2])
            assert np.all(np.isfinite(tool_gap)|np.isposinf(tool_gap))
            assert np.all(np.isfinite(food_gap)|np.isposinf(food_gap))
            hull = V[ConvexHull(V).vertices]
            food_px = project(hull@R.T+a.B/a.W+height[rows,None,None]*a.n,a.K)
            steel_px = project(head@R.T+tool_t[rows,None],a.K)
            frame = np.minimum(minimum_margin(food_px,640,480),minimum_margin(steel_px,640,480))
            ok = frame>=17.
            q0,q1 = fp[:,:2].min(0),fp[:,:2].max(0)
            near = a.Q[np.all((a.Q[:,:2]>=q0)&(a.Q[:,:2]<=q1),axis=1)]
            inside,ambiguous = endpoint_counts(near,fp,a.food['faces'],height[rows])
            clear = (inside+ambiguous)==0
            tally['in_frame_food_endpoints_clear'] = int((ok&clear).sum())
            tally['in_frame_steel_clear_food_endpoints_clear'] = int((ok&clear&(tool_gap>.001)).sum())
            tally.update(in_frame=int(ok.sum()),in_frame_and_steel_clear=int((ok&(tool_gap>.001)).sum()),
                         in_frame_and_food_clear=int((ok&(food_gap>.0005)).sum()),
                         all_static=int((ok&(food_gap>.0005)&(tool_gap>.001)).sum()))
            for k,j in enumerate(rows):
                r = (yaw,pitch,j,m[j],food_gap[k],tool_gap[k],frame[k],ids[j],(inside[k],ambiguous[k]))
                merit = dict(most_stable=(m[j],frame[k]),
                             best_joint_gap=(min(food_gap[k],tool_gap[k]),m[j]),
                             best_shaft_gap=(tool_gap[k],m[j]))
                if ok[k]:
                    merit['framed_joint'] = (min(food_gap[k],tool_gap[k]),m[j])
                    merit['framed_min_interior_points'] = (-inside[k]-ambiguous[k],tool_gap[k],m[j])
                    if tool_gap[k]>.001 and clear[k]:
                        merit['framed_clear_endpoint_screen'] = (m[j],food_gap[k])
                    if tool_gap[k]>.001:
                        merit['framed_free_spoon'] = (m[j],food_gap[k])
                for key,value in merit.items():
                    if key not in best or value>best[key][0]:
                        best[key] = value,r
    total = {k:sum(row[k] for row in table) for k in table[0] if k not in ('yaw','pitch')}
    print(a.name,total,flush=True)
    examples = {k:inspect(a,r,data) for k,(_,r) in best.items()}
    return dict(input_sha256=a.keys, scope='isolated static seats only', dx=DX.tolist(),dy=DY.tolist(),
                rim_height_W=RIM, guard_W=GUARD, total=total, by_orientation=table, rejected_examples=examples)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isalnum()
    directory = OUT/sys.argv[1]
    directory.mkdir(parents=True)
    for name in NAMES:
        result = scan(Scene(name))
        result['sha256'] = {k:digest(Path(__file__).with_name(k)) for k in ('overhang_geometry.py','overhang_support.py')}
        save(directory/(name+'.json'),result)
        for tag,val in result['rejected_examples'].items():
            print(tag,*(val[k] for k in ('heading_deg','pitch_deg','triangle_margin_W','food_column_gap_W',
                                          'steel_column_gap_W','head_frame_px')),flush=True)
