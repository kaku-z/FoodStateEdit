"""Bind verified pressure, rank actual camera trajectories, and emit only positive margins."""
from time import perf_counter
import numpy as np
from run_joint_pickup import (grasp, emit, save, withdraw, along_path, check_path, chromatic_scale)
from prepare_projected_pickup import sha
from foodstateedit.utensils.pressure_contact import squeeze, gap
from foodstateedit.utensils.equilibrium_pinch import interface, PRESS, OPENING
from foodstateedit.utensils.continuous_carry import carry
from foodstateedit.utensils.contact_actions import smooth
from foodstateedit.utensils.shaft_obstacles import approach
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.support_wrench import contact_demand, shafts, force_cone
from foodstateedit.utensils.natural_motion import apply
from force_optimizer import separated
from force_geometry import _right_margin
from force_balance import compressed, pressure_clear, _beta, BUDGET, H, MU
from com_margin import measure


def reconstruct(d, row):
    seeds,counts = d.screen(np.array([row['q']]))
    assert len(seeds)==1, (row['id'],counts)
    [(q,candidate)] = d.refine(seeds)
    assert np.allclose(q,row['q'],atol=1.e-10,rtol=0.)
    held,stats = compressed(d,candidate)
    assert held is not None and abs(stats['pressure_angle']-row['pressure_angle'])<1.e-9
    assert abs(stats['gap_W']-row['gap_W'])<1.e-9
    return candidate,held


def poses(path):
    states = [path(i/2.) for i in range(30,65)]
    tool = states[0][0]
    assert all(np.allclose(k[0]['vertices'],tool['vertices']) for k in states)
    P,M = (np.stack([k[i] for k in states]) for i in (1,2))
    return states,tool,P,M


def support(d,path):
    states,tool,P,M = poses(path)
    cert = measure(d.cam,tool,P,M,budget=BUDGET,h=H,mu=MU)
    assert [row['frame'] for row in cert['frames']]==list(range(30,65))
    return cert,states,tool,P,M


def check_exit(d,path):
    times = np.linspace(15.,32.,273)
    tool = path(15.)[0]
    rods = axes(tool,d.W).reshape(4,3)*d.W
    P = np.stack([path(t)[1] for t in times])
    shaft = rods@P[:,:3,:3].transpose(0,2,1) + P[:,None,:3,3]
    assert np.isfinite(shaft).all() and shaft[:,:,2].min()>0.
    return float(_right_margin(d.K,shaft).min())


def flight(d,distance,row,candidate,held,folder):
    cam = d.cam
    clearance = pressure_clear(d,candidate,row['pressure_angle'])
    log = dict(id=row['id'],q=row['q'],static_beta=row['beta'],closing_margin_W=clearance)
    if clearance<.001:
        return None,dict(log,rejected='neighbour_during_press')
    if row['projected_fraction']<=0.:
        return None,dict(log,rejected='occluded_at_closure')
    # This entry preview is only for the original contact-evidence check.
    # The budget and the exit are tested on the selected camera-space arc.
    preview = carry(cam,lambda t:held)
    evidence = interface(cam,[preview(i/2.) for i in range(30,65,4)])
    log['preview_visibility'] = evidence['minimum']
    if evidence['minimum']<=0.:
        return None,dict(log,rejected='hidden_in_preview')
    motion,record = withdraw(cam,lambda t:held,distance)
    edge = check_exit(d,motion)
    log.update(exit_margin_px=edge,endpoint=record)
    if edge<=0.:
        return None,dict(log,rejected='right_edge')
    record['minimum_exit_gap_px'] = along_path(cam,motion)
    rods = axes(held[0],d.W)
    gap_w = min(d.test(motion(t)[1],rods).min() for t in np.linspace(15.,32.,545))
    log['air_neighbour_gap_W'] = float(gap_w)
    if gap_w<=0.:
        return None,dict(log,rejected='neighbour_during_lift')
    cert,states,_,_,_ = support(d,motion)
    assert cert['kind']=='chopsticks' and len(cert['frames'])==35
    actual = interface(cam,states)
    log.update(radius_W=cert['radius_W'],worst_frame=cert['worst_frame'],
               support_min=min(k['beta'] for k in cert['frames']),
               infeasible=cert['infeasible'],actual_visibility=actual['minimum'])
    save(folder/(row['id']+'.json'),dict(static=row,flight=log,certificate=cert,visibility=actual))
    if actual['minimum']<=0.:
        return None,dict(log,rejected='hidden_in_transfer')
    return (motion,record,cert,evidence,actual),log


def entry_window(d,path):
    """Fit both open tips through the right edge, leaving pressure poses unchanged."""
    # Translate in the plate plane. A single scalar gives linear homogeneous
    # screen inequalities for the full rounded tips. Use the smallest shift.
    e = d.cam['axes'][:,1]
    assert abs(e@d.n)<1.e-10 and np.isclose(e@e,1.)
    ray = d.K@e*d.W
    lo,hi = -.13,.13
    for t in np.arange(0.,6.,1./48):
        tool,P,_ = path(t)
        ends = tool['vertices'].reshape(2,62,3)[:,:49].reshape(-1,3)
        pixels = apply(P,ends)@d.K.T
        assert pixels[:,2].min()>0.
        scale = 1.-smooth(t/6.)
        assert scale>0. and ray[1]>max(22.*ray[2],458.*ray[2])
        lo = max(lo,float(np.max(22.*pixels[:,2]-pixels[:,1])/(scale*(ray[1]-22.*ray[2]))))
        hi = min(hi,float(np.min(458.*pixels[:,2]-pixels[:,1])/(scale*(ray[1]-458.*ray[2]))))
    if lo>hi:
        return None,dict(rejected='open_tip_window',bounds_W=[lo,hi])
    offset = float(np.clip(0.,lo,hi))
    def corrected(t):
        tool,P,M = path(t)
        if t<6.:
            P = P.copy()
            P[:3,3] += (1.-smooth(t/6.))*offset*d.W*e
        return tool,P,M
    tool,P,_ = corrected(0.)
    screen = apply(P,tool['vertices'])@d.K.T
    start_px = float(np.min(screen[:,0]/screen[:,2]))
    if start_px<640.:
        return None,dict(rejected='entry_already_visible',start_px=start_px)
    return corrected,dict(offset_W=offset,bounds_W=[lo,hi],axis=e.tolist(),
                          initial_leftmost_px=start_px,end_before_entry_clock_t12=6.)


def bind(d,candidate,row,plan):
    cost,P,width,pair,geometry = candidate
    flight_path,_,_,evidence,actual = plan
    selection = dict(friction=MU,tolerance_W=[H,.001],plate_m=.25,budget_mg=BUDGET,
                     geometry_id=row['id'],pressure=row,preview=evidence,transfer=actual)
    def select(c):
        assert c is d.cam
        return P,width,pair,dict(geometry,cost=float(cost),selection=selection)
    insertion,stats = squeeze(d.cam,compression=PRESS,select=select,max_opening=OPENING)
    insertion,window = entry_window(d,insertion)
    if insertion is None:
        return None,window
    stats['open_tip_window'] = window
    print('entry correction',window,flush=True)
    insertion,lift = approach(d.cam,d.scene,insertion,lead=True)
    clearance = check_path(d.cam,d.scene,insertion,stop=15)
    if min(clearance['minimum'])<=0.:
        return None,dict(rejected='neighbour_at_entry',gap_W=clearance['minimum'])
    tool,p0,m0 = flight_path(15.)
    jaw,p1,m1 = insertion(15.)
    assert np.max(abs(jaw['vertices']-tool['vertices']))<1.e-9*d.W
    assert np.allclose(p0,p1) and np.allclose(m0,m1)
    # Sweeping past an obstacle before pressure can change the food clearance.
    # Test the same free-entry times as the native grasp procedure before binding.
    lowest = np.inf
    for t in np.linspace(3.,14.,353):
        mesh,p,m = insertion(t)
        pts = apply(np.linalg.solve(p,m),d.cloud)/d.W
        lowest = min(lowest,min(gap(pts,r,np.zeros(3)) for r in axes(mesh,d.W)))
    if lowest<=-H:
        return None,dict(rejected='entry_hits_food',min_gap_W=float(lowest))
    return insertion,dict(stats,neighbours=clearance,entry_above_neighbours=lift)


def finish(folder,keys,x,d,row,candidate,plan,insertion,stats):
    cam = d.cam
    air,record,cert,_,_ = plan
    assert cert['radius_W'] is not None and cert['radius_W']>0. and not cert['infeasible']
    def press(c):
        assert c is cam
        return insertion,stats
    engage,engage_info = grasp(cam,folder,press)
    save(folder/'engage.json',engage_info)
    def path(t):
        return air(t) if t>=15. else engage(t)
    clearance = check_path(cam,d.scene,path)
    assert min(clearance['minimum'])>0. and clearance['collisions']==0
    record['minimum_exit_gap_px'] = along_path(cam,path)
    _,tool,P,M = poses(path)
    C,B,Y = contact_demand(cam,tool,P,M,.25,thin=13)
    G = force_cone(shafts(Y,tool,d.W,.001),C,MU,count=12)
    beta = np.array([[f['beta'] for f in cert['frames']],[_beta(G,b) for b in B]])
    assert beta.shape==(2,35) and beta.min()>1./BUDGET and np.all(beta[1]>=beta[0]-1.e-7)
    record.update(support_min=beta.min(1).tolist(),neighbour_min=clearance['minimum'],
                  force_geometry=row['id'],budget_mg=BUDGET,com_radius_W=cert['radius_W'])
    save(folder/'bound_contact.json',dict(capacity=beta.tolist(),obstacles=clearance))
    save(folder/'withdraw.json',record)
    def sample(camera,t):
        assert camera is cam
        return path(t)
    emit(cam,keys,x,folder,sample,record,profile=chromatic_scale,unseen=d.scene['state'])
    with np.load(folder/'motion.npz') as archive:
        assert np.array_equal(archive['poses_camera'][30:],P)
        assert np.array_equal(archive['material_poses_camera'][30:],M)
        assert np.array_equal(archive['tool_vertices'][30],tool['vertices'])
    cert.update(input_sha256=keys,motion_sha256=sha(folder/'motion.npz'))
    save(folder/'com_margin.json',cert)
    save(folder/'result.json',dict(status='accepted',selected=row['id'],
         radius_W=cert['radius_W'],worst_frame=cert['worst_frame'],
         peak_required_normal_mg=cert['peak_required_normal_mg'],elapsed_s=perf_counter()-d.start))
    print('accepted',row['id'],'radius',cert['radius_W'],'worst f',cert['worst_frame'],
          'peak mg',cert['peak_required_normal_mg'],flush=True)


def execute(folder,keys,x,d,distance,rows):
    flights = folder/'flights'
    flights.mkdir()
    possible = [row for row in rows if 'radius_W' in row]
    # A nominally weak grasp can still be measured on its actual transfer.
    ordered = possible if possible else sorted(rows,key=lambda k:-k['beta'])
    chosen = separated(ordered,32,.10 if possible else .025)
    assert chosen
    ranked = []
    log = []
    for row in chosen:
        candidate,held = reconstruct(d,row)
        plan,info = flight(d,distance,row,candidate,held,flights)
        log.append(info)
        if plan is None:
            print('filtered',row['id'],info['rejected'],flush=True)
            continue
        cert = plan[2]
        radius = cert['radius_W']
        score = (radius is not None, radius if radius is not None else 0., info['support_min'])
        ranked.append((score,row,candidate,plan))
        print('flight',row['id'],'radius',radius,'min beta',info['support_min'],
              'visibility',info['actual_visibility'],'elapsed',perf_counter()-d.start,flush=True)
        if len(ranked)==6:
            break
    save(folder/'flight_summary.json',log)
    if not ranked:
        save(folder/'result.json',dict(status='rejected',best_static=ordered[0],
             reason='no transfer met all non-force constraints',elapsed_s=perf_counter()-d.start))
        print('REJECTED: no visually and geometrically valid transfer',flush=True)
        return
    rejected = []
    for score,row,candidate,plan in sorted(ranked,key=lambda a:a[0],reverse=True):
        if not score[0] or score[1]<=0.:
            break
        insertion,stats = bind(d,candidate,row,plan)
        if insertion is None:
            rejected.append(dict(id=row['id'],**stats))
            print('rejected on approach',row['id'],stats,flush=True)
            continue
        save(folder/'entry_rejections.json',rejected)
        finish(folder,keys,x,d,row,candidate,plan,insertion,stats)
        return
    score,row,candidate,plan = max(ranked,key=lambda a:a[0])
    _,tool,P,M = poses(plan[0])
    np.savez_compressed(folder/'rejected_transfer.npz',poses_camera=P,
                        material_poses_camera=M,tool_vertices=tool['vertices'],tool_faces=tool['faces'])
    cause = 'entry_constraints' if score[0] and score[1]>0. else 'wrench_budget'
    save(folder/'result.json',dict(status='rejected',reason=cause,best_geometry=row,entry_rejections=rejected,
         radius_W=plan[2]['radius_W'],infeasible=plan[2]['infeasible'],first_frame=30,
         peak_required_normal_mg=plan[2]['peak_required_normal_mg'],elapsed_s=perf_counter()-d.start))
    print('REJECTED',row['id'],'radius',plan[2]['radius_W'],'peak mg',
          plan[2]['peak_required_normal_mg'],flush=True)

