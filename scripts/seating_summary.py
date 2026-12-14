"""Summarize both development cases and independently check the signed contact separator."""
from seating_diagnose import OUT, T, sys, np, read, load, save, sha, MU, H, analytic_normal, unit, solid_center, apply
from foodstateedit.utensils.swept_spoon import full_support
from foodstateedit.utensils.support_hull import boundary


def same_axis(scene, food, state, reference):
    """Keep support_record's plate-normal construction, changing only the near-contact band."""
    W, O, n = float(scene['W']), scene['plate'][:3,3], scene['plate'][:3,2]
    ex = unit(np.array([1.,0.,0.])-n[0]*n)
    U = np.column_stack([ex,np.cross(ex,n),n])
    cam = dict(kind='spoon', axes=U, origin=O, W=W, food=food)
    tool = dict(vertices=state['tool_vertices'][28], faces=state['tool_faces'])
    P, M = state['poses_camera'][28], state['material_poses_camera'][28]
    C = solid_center(food)
    B0 = C-((C-O)@n)*n
    B = apply(M, B0)
    height = (B-O)@n/W
    B -= n*height*W
    rows = full_support(cam,tool)(cam,B0,B,boundary(food),M[:3,:3],P,tool)
    normal = M[:3,:3]@n@U
    gap = height - rows@normal/normal[2]
    xy = rows[:,:2] - (apply(M,C)-B) @ U[:,:2]/W
    theta = np.arange(256)*(2*np.pi/256)
    axes = np.array([np.sin(theta),np.cos(theta)])
    out = []
    for h in (.002,H):
        select = gap < h
        assert select.any()
        margin = (xy[select]@axes).max(0).min()
        out.append(dict(h_W=h, count=int(select.sum()), margin_W=float(margin)))
    assert out[0]['count'] == reference['contact_points']
    assert abs(out[0]['margin_W']-reference['gravity_margin_W']) < 1e-9
    return out


def continuous_bound(folder):
    """Independent circular-friction check, without discretizing friction directions.

    For y=(a,b), y dot [f,(p-C) x f] = [a + b x (p-C)] dot f. At a fixed unit
    normal n the maximum for unit normal pressure is d.n + mu*|d x n|. A spherical
    cap containing all normals on a patch gives a single set of possible forces
    on that patch. The supremum of affine functions of p is convex, so evaluating
    the cap support at polygon vertices gives an upper bound on the whole patch.
    """
    data, area = read(folder/'geometry.json'), read(folder/'contact_polygons.json')
    C = np.array(data['C_tool_W'])
    demands = np.array(area['demands'])
    verdict = {}
    for name in ('analytic', 'faceted'):
        test = data[name]
        assert test['strict']
        y = np.array(test['normal'])
        scores = []
        for patch in area['patches']:
            p = np.array(patch['points_W'])
            if name == 'analytic':
                n = analytic_normal(p.mean(0, keepdims=True))[0]
                spread = np.arccos(np.clip((analytic_normal(p) @ n).min(),-1.,1.)) + 1e-9
            else:
                n = np.array(patch['facet_normal'])
                spread = 1e-9
            d = y[:3] + np.cross(y[3:], p-C)
            theta = np.arccos(np.clip(unit(d) @ n, -1., 1.))
            # Max cos(q)+mu sin(q) on [theta-spread,theta+spread] intersected with [0,pi].
            angle = np.clip(np.arctan(MU), np.maximum(0.,theta-spread), np.minimum(np.pi,theta+spread))
            scores.extend(np.linalg.norm(d, axis=1)*(np.cos(angle)+MU*np.sin(angle)))
        demand = demands @ y
        assert max(scores) < -1.e-7 and demand.min() > 1.e-7
        verdict[name] = dict(upper_bound_per_unit_normal=float(max(scores)),
                             minimum_demand_score=float(demand.min()), normal=y.tolist())
    return verdict


def supplements(sid, plan, extras):
    bounds, forces = [OUT/k for k in extras]
    audit = read(bounds/(sid+'_spoon')/'bound.json')
    data = read(forces/'three_contacts.json')[sid]
    assert audit['motion_sha256'] == data['motion_sha256'] == sha(plan/'motion.npz')
    assert audit['withdraw_sha256'] == sha(plan/'withdraw.json')
    assert audit['frustum_margin_px'] == 17 and audit['min_frustum_plane_lower_W'] > 0.
    assert audit['min_plate_lower_W'] > 0. and audit['clearance_W'][0] > .0005
    spans = np.array([r['t'] for r in audit['intervals']])
    assert spans.shape == (audit['interval_count'],2)
    assert spans[0,0] == 0. and spans[-1,1] == 1. and (spans[:,1] > spans[:,0]).all()
    assert np.array_equal(spans[:-1,1],spans[1:,0])
    q = audit['upper_witness']
    bary = np.array(q['coordinates'])
    assert bary.min() >= 0. and abs(bary.sum()-1.) < 1e-10
    delta = bary @ q['vertices_W'] - q['column_W']
    assert np.max(abs(delta-[0.,0.,audit['clearance_W'][1]])) < 1e-10
    assert data['h_W'] == 1.e-8 and data['mu'] == MU and data['budget_mg'] == 5.
    assert data['all_three_required'] and data['min_contact_bound_mg'] > 0.
    # Check the dual objective without relying on the 32-sided search polygon.
    pts,norm = [np.array(data[k]) for k in ('points_W','normals')]
    assert pts.shape == norm.shape == (3,3)
    assert np.max(abs((norm*norm).sum(1)-1.)) < 1e-10
    frames = read(plan/'force_after.json')['frames']
    assert len(data['frames']) == 35
    for a,b in zip(data['frames'],frames,strict=True):
        assert a['frame'] == b['frame'] and a['demand'] == b['demand']
        loads = np.array(a['loads_mg'])
        assert np.min(loads) > 0. and loads.sum() <= 5.
        for idx,pair in enumerate(a['dual']):
            assert len(pair) == 2
            for s,d in zip((1.,-1.),pair,strict=True):
                y,alpha = np.array(d['demand_dual']),d['budget_dual']
                field = y[:3]+np.cross(y[3:],pts-data['C_tool_W'])
                tangent = field - (field*norm).sum(1)[:,None]*norm
                support = (field*norm).sum(1)+MU*np.linalg.norm(tangent,axis=1)
                assert alpha <= 0. and np.all(support + alpha < s*np.eye(3)[idx])
                assert abs(y@a['demand']+5.*alpha-d['lower_bound_mg']) < 1e-10
                assert d['lower_bound_mg'] <= s*loads[idx]+1e-8
    return dict(continuous_lift={k:audit[k] for k in ('clearance_W','upper_witness_frame','neighbours',
                'interval_count','min_plate_lower_W','frustum_margin_px','min_frustum_plane_lower_W')},
                numerical_contacts={k:data[k] for k in ('points_W','max_gap_W','bounds_mg',
                'min_contact_bound_mg','all_three_required')},
                continuous_source=bounds.relative_to(OUT).as_posix(),
                contacts_source=forces.relative_to(OUT).as_posix())


def compare(name, run, check, extras):
    old = T/'click/grid'/name
    new = OUT/run/name
    evidence = OUT/check/name
    stamp = read(new/'validated.json')
    report = read(new/'force_after.json')
    first = read(new/'force_before.json')
    assert read(T/'ray_click1'/name/'force_before.json') == first
    assert read(old/'request.json') == read(new/'request.json')
    assert read(old/'initial.json') == read(new/'initial.json')
    assert read(old/'withdraw.json') == read(new/'initial_withdraw.json')
    assert sha(new/'motion.npz') == stamp['motion_sha256'] == read(evidence/'primal.json')['motion_sha256']
    assert sha(new/'control.npz') == stamp['control_sha256']
    assert sha(old/'control.npz') == read(old/'complete.json')['control_sha256']
    assert not report['infeasible'] and report['radius_W'] > 0.
    assert all(0 < r['required_normal_mg'] <= 5. for r in report['frames'])
    assert all(k in report for k in ('assumed_plate_m','rays_per_contact','thin','fps','h_W','mu','budget_mg'))
    geom = read(new/'geometry.json')
    snapshot = read(new/'seat.json')
    arc = read(new/'arc_search.json')
    tests = read(evidence/'supplement.json')['tests']
    motion = [load(d/'motion.npz') for d in (old,new)]
    src = T/'click/inputs'/name.split('_')[0]
    scene, food = load(src/'scene.npz'), load(src/'surface.npz')
    plate_test = [same_axis(scene, food, data, read(d/'solid_support.json')['rows'][-1])
                  for d, data in zip((old,new), motion, strict=True)]
    P, M = [np.stack([b[k] for b in motion]) for k in ('poses_camera','material_poses_camera')]
    assert P.shape == M.shape == (2,65,4,4)
    assert np.max(abs(P[1,:31]-P[0,:31])) < 1e-9
    assert np.max(abs(M[1,:15]-M[0,:15])) < 1e-9
    if 'reason' in snapshot:
        assert not first['infeasible'] and not (new/'potential_trace.json').exists()
        assert snapshot['change_deg'] == 0 and np.max(abs(M[0,:31]-M[1,:31])) < 1e-9
    else:
        trace = read(new/'potential_trace.json')
        assert trace['success'] and len(trace['evaluations']) == snapshot['evaluations']
        assert snapshot['new_com_W'] < snapshot['old_com_W']
        assert snapshot['change_deg'] > 0 and np.max(abs(M[1,30]-M[0,30])) > 0.
    assert np.max(abs(P[1,30:,:3,:3]-P[0,30:,:3,:3])) < 1e-9 or arc['required']
    old_poses, new_poses = [np.array([p,m]) for p,m in zip(P,M,strict=True)]
    delta_pose = float(np.mean(np.abs(new_poses-old_poses)))
    assert delta_pose > 0. and np.isfinite(delta_pose)
    clips = []
    for d in (old,new):
        with np.load(d/'control.npz', allow_pickle=False) as parts:
            video = np.bitwise_xor.accumulate(parts['xor'], axis=0)
        assert video.dtype == np.uint8 and video.shape == (65,480,640,3)
        clips.append(video)
    assert np.array_equal(clips[0][0], clips[1][0])
    changes = np.array([np.abs(a.astype(np.int16)-b).mean() for a,b in zip(*clips, strict=True)])
    active = np.flatnonzero(changes > 0.)
    assert len(active) > 0 and active[0] >= 15 and np.isfinite(changes).all()
    full = read(new/'full_sweep.json')
    fine = read(new/'lift_close_approach.json')
    entry = read(new/'neighbours.json')
    assert len(full['t12']) == 1025 and len(entry['t12']) == 721
    spoon_clearance = min(full['minimum']['spoon_neighbour_W'], fine['minimum']['spoon_neighbour_W'],
                          -entry['new_max_intrusion_W'])
    assert spoon_clearance > .0005
    prior, current = [read(p/'withdraw.json') for p in (old,new)]
    results = dict(plan=new.relative_to(T).as_posix(), validated=stamp, before_infeasible=first['infeasible'],
                after_infeasible=report['infeasible'], before_radius_W=first['radius_W'],
                before_peak_mg=first['peak_required_normal_mg'], worst_frame=report['worst_frame'],
                peak_frame=max(report['frames'], key=lambda r:r['required_normal_mg'])['frame'],
                old_contacts=first['contact_samples'][0], new_contacts=report['contact_samples'][0],
                plate_gap_before=plate_test[0], plate_gap_after=plate_test[1],
                seat_rotation_change_deg=snapshot['change_deg'], new_static_margin_W=geom['overlay_gravity_margin_W'],
                shaft_chord_pitch_deg=[geom['shaft_chord_pitch_deg_30_64'][i] for i in (0,-1)],
                spoon_neighbour_min_W=spoon_clearance, close_approach_count=len(fine['t12']),
                lift_initial_min_W=read(new/'lift_initial.json')['minimum']['spoon_neighbour_W'],
                lift_jerk=[prior['jerk'],current['jerk']],
                seat_support=read(new/'solid_support.json')['stats'],
                source_hash=sha(old/'motion.npz'), pose_delta_l1=delta_pose, active_rgb_frames=active.tolist(),
                rgb_delta_l1=float(changes.mean()), rgb_delta_l1_per_frame=changes.tolist(),
                terminal_shift_px=float(np.linalg.norm(np.array(current['goal'])-prior['goal'])),
                max_primal_residual=read(evidence/'primal.json')['max_residual'],
                supplemental={k:{field:r[field] for field in ['infeasible','unique_locations_1e8','max_gap_W'] +
                              (['peak_mg','min_radius_W'] if not r['infeasible'] else [])} for k,r in tests.items()})
    if first['infeasible']:
        results['old_continuous_certificate'] = continuous_bound(OUT/'audit1'/name)
    if extras:
        results['additional_checks'] = supplements(name.split('_')[0],new,extras)
    print(name, 'pose delta_l1', delta_pose, 'RGB delta_l1', changes.mean(), 'active', len(active),
          'narrowest sampled spoon-neighbour clearance', spoon_clearance, flush=True)
    return results


if __name__ == '__main__':
    assert len(sys.argv) in (4,6) and all(arg.isalnum() for arg in sys.argv[1:])
    run, check, tag, *extras = sys.argv[1:]
    dest = OUT/tag
    dest.mkdir()
    cases = {sid:compare(sid+'_spoon',run,check,extras) for sid in ('s03','s01')}
    # First successful s03 render and the common-code repeat should match exactly.
    for file in ('control.npz','motion.npz'):
        a,b = [load(OUT/label/'s03_spoon'/file) for label in ('r1',run)]
        assert a.keys() == b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
    save(dest/'summary.json',dict(cases=cases, s03_array_repeat_verified=True,
         scope='Two development scenes. Analytic controls and estimated geometry, no execution trial.'))
