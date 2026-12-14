"""Dense CPU verification of a fork contact. No search over trajectories or material clocks."""
from skewer_core import (np, cv2, hits, apply, project, minimum_margin, neighbour_trace, entry,
                         prong_profile, travel, HELD, GRIP, HANDLE, metrics, pose, solid_center)
from foodstateedit.utensils.contact_actions import smooth
from foodstateedit.utensils.support_wrench import dynamics, force_cone
from foodstateedit.utensils.projected_pickup import cross_edge, occlusion
from foodstateedit.utensils.geometry import ForkSpec
from phase_density import costs, LIMIT
from clock_limit import time_polynomial
from com_margin import _ray, SCALE
from skewer_view import exposure, evidence, landing

CONTACT = np.linspace(6.,14.,97)
EARLY = np.linspace(0.,14.,337)


def assembly(g,C,height):
    raw = entry(g,C)
    def before(t):
        tool,P,_ = raw(t)
        P[:3,3] += g.W*g.n*height*(1.-smooth((t-5.)/4.))
        return tool,P,g.press(t)
    def after(t):
        assert 14.<=t<=32.
        M = g.post((t-14.)/18.)[0]
        return g.tool, M@C, M
    return before, after


def gap_summary(values):
    assert not np.isnan(values).any() and not np.isneginf(values).any()
    count = int(np.isfinite(values).sum())
    return dict(overlapping_samples=count, disjoint_samples=len(values)-count,
                min_W=float(values.min()) if count else None,
                negative_samples=int((values<0).sum()))


def check_contact(g,C,depths):
    # Recompute the exact section on the deformed food at all original sampling instants.
    raw = entry(g,C)
    table = []
    for t in CONTACT:
        P = raw(t)[1]
        M = g.press(t)
        local = apply(np.linalg.solve(P,M),g.V)/g.W
        d, exits = prong_profile(local,g.F,g.tip)
        # A previous exit in the already traversed segment would allow a second lobe.
        advance = max(0.,.075+(P[:3,3]-C[:3,3])@C[:3,0]/g.W) if t>=9 else 0.
        if np.min(exits)<=advance+1.e-8:
            return 'disconnected'
        table.append(d)
        if t<=9. and max(d)>0.:
            return 'early_hit'
        if len(table)>1 and min(np.subtract(table[-1],table[-2])) < -1.e-6:
            return 'reversal'
    d = np.asarray(table)
    assert d.shape==(97,4) and np.isfinite(d).all()
    if (d[-1]>=.015).sum()<2 or d[-1].max()>=.075:
        return 'shallow'
    assert np.max(abs(d[-1]-depths))<1.e-7
    onset = CONTACT[(d>0).any(1)][0]
    if onset!=g.onset:
        return 'timing'
    if abs(d[-1].max()-g.depth.max())>1.e-8:
        return 'stroke'
    # A real profile, not just the tip origin. The full 16-vertex front ring
    # and the next ring of each counted tine must be between upper/lower surfaces.
    tip = g.tool['vertices'][:4*14*16].reshape(4,14,16,3)[:,:2]
    pts = apply(C,tip.reshape(-1,3))
    q = project(pts,g.K)
    top = hits(g.V,g.F[g.food['observed_faces']],g.K,q)[0]
    base = hits(g.V,g.F[g.food['bottom_faces']],g.K,q)[0]
    inside = (np.isfinite(base)&(top<pts[:,2])&(pts[:,2]<base)).reshape(4,-1).all(1)
    if (inside&(d[-1]>=.015)).sum()<2:
        return 'ring'
    return dict(frame12=CONTACT,depth_W=d,onset12=onset,full_front_rings=inside,
                embedded=int((inside&(d[-1]>=.015)).sum()),min_step_W=float(np.diff(d,axis=0).min()))


def visual_contact(g,C,d):
    cues = evidence(g,C,d)
    if cues['at_bind']<2 or cues['late_min']<2:
        return 'no_cue'
    # Both ends of at least two prongs change from visible steel to a buried tip.
    P = entry(g,C)(9.)[1]
    tip = apply(P,g.tip*g.W)
    q = project(tip,g.K)
    if not ((q>=0)&(q<[640,480])).all():
        return 'approach_tip'
    u,v = q.astype(int).T
    front = hits(g.V,g.F,g.K,q)[0]
    clear = (tip[:,2]<=front)&(tip[:,2]<=g.cam['bg_depth'][v,u]+.001*g.W)
    shift = np.linalg.norm(q-project(apply(C,g.tip*g.W),g.K),axis=1)
    visible = clear & cues['visible_crossings'][0] & (shift>=2.)
    if visible.sum()<2:
        return 'foreshortening'
    return dict(cues, visible_before=clear, advance_px=shift, outside_to_buried=visible)


def grip_support(g,C,d):
    # Sample actual lateral triangle centroids from embedded sections of forged
    # tines. Each sample is verified inside the original closed food mesh.
    vertices, F = g.tool['vertices']/g.W,g.tool['faces']
    body = np.all(F<4*14*16,axis=1)
    tri = vertices[F[body]]
    idx = F[body,0]//(14*16)
    assert np.all(F[body]//(14*16)==idx[:,None])
    p = tri.mean(1)
    n = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    # Use one of each eight side triangles (four orthogonal azimuths per span).
    usable = (d[idx]>=.015)&(-p[:,0]>=.001)&(-p[:,0]<d[idx]-.0005)
    side = (np.ptp(tri[:,:,0],axis=1)>.0001)&(abs(n[:,0])<.8)
    usable &= side & (F[body,0]%4==0)&(tri[:,1,0]<tri[:,0,0])
    # Exclude the second diagonal of a quad. The first two indices run along x.
    usable &= (F[body,1]-F[body,0]==16)
    idx,p,n = idx[usable],p[usable],n[usable]
    if len(p)<4:
        return dict(status='insufficient_side_contact')
    pts = apply(C,p*g.W)
    q = project(pts,g.K)
    top = hits(g.V,g.F[g.food['observed_faces']],g.K,q)[0]
    bottom = hits(g.V,g.F[g.food['bottom_faces']],g.K,q)[0]
    inside = np.isfinite(bottom)&(pts[:,2]>top+.0005*g.W)&(pts[:,2]<bottom-.0005*g.W)
    count = np.bincount(idx[inside],minlength=4)
    if (count>=4).sum()<2:
        return dict(status='too_few_embedded_flanks',contacts=count)
    center = g.center/g.W
    contacts = [(pts[inside]/g.W, n[inside]@C[:3,:3].T)]
    G = force_cone(contacts,center,.4,count=12)
    P = g.M[28:].copy()
    P[:,:3,3] /= g.W
    loads = dynamics(g.V/g.W,g.F,center,P,g.n,.25,24.)
    assert loads.shape==(37,6) and G.shape==(6,int(count.sum())*12)
    planes = np.c_[G.T*SCALE, -np.ones(G.shape[1])]
    rows = []
    for f,load in enumerate(loads,28):
        beta,_,_,error = _ray(G,planes,np.zeros(6),load,1.)
        if beta<=0:
            return dict(status='outside_cone',frame=f,contacts=count)
        rows.append(dict(frame=f,required_normal_mg=1./beta,residual=error,demand=load))
    peak = max(r['required_normal_mg'] for r in rows)
    return dict(status='feasible' if peak<=5. else 'over_budget', peak_mg=peak, budget_mg=5.,
                mu=.4,plate_m=.25,contacts=count,frames=rows)


def dynamics_gate(g,C):
    # Preserve the baseline phase map. Re-evaluate the new virtual wrist at its
    # own initial location, using the original continuous power/jerk thresholds.
    def body(s):
        _,M,X = g.path(s,g.theta)
        P = M@C
        return np.stack([X/g.W,P[:,:3,:3]@GRIP+P[:,:3,3]/g.W],axis=1)
    f = time_polynomial(g.d)
    check, err = costs(body,g.knots,f,192)
    ratios = check(g.meta['time_eta'])
    if (ratios[:3]-LIMIT[:3]).max()>=.004 or ratios[-1].max()>=1.:
        return 'clock'
    logs = []
    for u in [np.linspace(0,1,121),g.phase(np.linspace(0,1,145))]:
        _,M,X = g.path(u,g.theta)
        logs.append(metrics(M@C,X,g.W))
    sampled = logs[1]/logs[0]
    if (sampled>=np.array([[1.16],[1.20],[1.13]])).any():
        return 'dynamics'
    return dict(eta=g.meta['time_eta'],maxima=ratios.max(1),ratios=ratios,sampled=sampled,fit_error=err)


def route(g,C):
    # The same 12 Hz incoming Hermite path. A vertical approach correction dies
    # with zero speed and acceleration at t=9, leaving the axial stroke intact.
    raw = entry(g,C)
    approach = np.stack([raw(t)[1] for t in EARLY])
    gaps = neighbour_trace(g,approach)
    zero = EARLY>=9.
    if gaps[zero].min()<=0.:
        return 'stroke_collision'
    bump = 1.-smooth((EARLY-5.)/4.)
    # Only finite distances below 0.1% plate width request clearance. Vertical
    # motion is orthogonal to the column plane so this correction is exact.
    needs = (~zero)&(gaps<.001)
    height = float(np.max((.001-gaps[needs])/bump[needs],initial=0.))
    if height>=.13:
        return 'entry_height'
    approach[:,:3,3] += g.n*(height*g.W*bump[:,None])
    held = g.bound@C
    both = np.concatenate([approach,held])
    steel = travel(both,g.hull)
    zmin = float(steel[...,2].min()/g.W)
    floor = float(((steel-g.o)@g.n).min()/g.W)
    if zmin<=.05 or floor<=0.:
        return 'clearance'
    head = travel(held,g.head)
    food = travel(g.bound,g.food_hull)
    margin = minimum_margin(project(np.concatenate([food,head],axis=1),g.K),640,480)
    if margin.min()<17 or min(margin[0],margin[-1])<18:
        return 'head'
    if ((food-g.o)@g.n).min()<-1.e-7*g.W:
        return 'food_floor'
    start = project(steel[0],g.K)[:,0].min()
    tip = project(approach[:217,:3,3],g.K)
    if start<640 or np.diff(tip[:,0]).max()>1.e-6:
        return 'entry_direction'
    a,b,tail = project(travel(both,HANDLE*g.W),g.K).transpose(1,0,2)
    if (b[:,0]<=a[:,0]).any() or b[-1,0]<=644. or (tail[:,0]<=640.).any():
        return 'tail'
    edge = a[:,1]+(640-a[:,0])*(b[:,1]-a[:,1])/(b[:,0]-a[:,0])
    if edge.min()<=22 or edge.max()>=458:
        return 'edge'
    origin = pose(C[:3,:3],g.mid)
    for contact in (C,origin):
        ray = project(apply(contact,np.array([[0.,0.,0.],[-.05,0.,0.]])),g.scene['K'])
        if ray[1,0]<=ray[0,0]:
            return 'contact_heading'
        if not .07*288 < cross_edge(contact,g.scene['K'],384) < .94*288:
            return 'contact_edge'
    # Recheck at half-steps as well. Disjoint triangle/column footprints have
    # no vertical constraint and are explicitly counted in each record.
    before, _ = assembly(g,C,height)
    extra = np.stack([before(t)[1] for t in (EARLY[1:]+EARLY[:-1])/2])
    early = np.vstack([approach,extra])
    agap = neighbour_trace(g,early)
    if agap.min()<=0:
        return 'approach_collision'
    keep = neighbour_trace(g,held)
    if keep.min()<=0:
        return 'carry_collision'
    # No handle or shoulder can be embedded at contact. In local coordinates
    # this non-tine part begins at x=-0.119 W. Check it at the full insertion.
    vertices = apply(C,g.tool['vertices'][4*14*16:])
    if steel_inside(g,vertices).any():
        return 'shoulder'
    # Sample the actual tapered front sections during approach, before t=9.
    tips = g.tool['vertices'][:4*14*16].reshape(4,14,16,3)[:,:4].reshape(-1,3)
    for t in np.linspace(6.,9.,37):
        p = apply(before(t)[1],tips)
        if steel_inside(g,p).any():
            return 'early_steel'
    overlap = occlusion(apply(C,g.tool['vertices']),g.state['state']['after_depth'],g.scene['K'],g.W)
    hand = held[:,:3,:3]@GRIP+held[:,:3,3]/g.W
    delta = hand[-1]-hand[0]
    back = hand[0]-g.center/g.W
    back -= g.n*(back@g.n)
    out = delta@back/np.linalg.norm(back)
    assert out>.015 and delta@g.n>.02 and np.linalg.norm(delta)<.53
    return dict(approach_height_W=height, entry=gap_summary(agap), carry=gap_summary(keep),
                edge_y=[edge.min(),edge.max()],min_tail_x=tail[:,0].min(),end_handle_x=b[-1,0],
                min_start_x=start, min_z_W=zmin, min_clearance_W=floor, min_margin_px=margin.min(),
                end_margin_px=margin[-1], pull_W=np.linalg.norm(delta), rise_W=delta@g.n,
                withdrawal_W=out, projected_overlap_fraction=overlap)


def steel_inside(g,xyz):
    q = project(xyz,g.K)
    keep = ((q>=0)&(q<[640,480])).all(1)
    result = np.zeros(len(xyz),bool)
    if keep.any():
        top = hits(g.V,g.F[g.food['observed_faces']],g.K,q[keep])[0]
        bottom = hits(g.V,g.F[g.food['bottom_faces']],g.K,q[keep])[0]
        result[keep] = np.isfinite(bottom)&(xyz[keep,2]>top+1.e-7*g.W)&(xyz[keep,2]<bottom)
    return result


def assess(g,row,base):
    C = np.array(row['contact'])
    d = np.array(row['depths'])
    end = landing(g,C)
    if end['over_source'] or end['visible']<max(.54,base['landing']['visible']-.025):
        return 'landing'
    visible = visual_contact(g,C,d)
    if isinstance(visible,str):
        return visible
    metrics = exposure(g,C)
    if not (metrics['late']['loss']<base['exposure']['late']['loss']
            and metrics['held']['loss']<base['exposure']['held']['loss']):
        return 'not_improved'
    geometry = route(g,C)
    if isinstance(geometry,str):
        return geometry
    contact = check_contact(g,C,d)
    if isinstance(contact,str):
        return contact
    clock = dynamics_gate(g,C)
    if isinstance(clock,str):
        return clock
    support = grip_support(g,C,d)
    if support['status']!='feasible':
        return support['status']
    cue = .5*(visible['at_bind']+visible['late_mean'])
    cost = metrics['cost']+.003*(4-contact['embedded'])+.002*(4-cue)
    return dict(contact=contact,route=geometry,clock=clock,support=support,view=visible,
                exposure=metrics,landing=end,cost=cost,choice=row)
