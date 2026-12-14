"""Independent force witnesses and stricter contact checks, without changing the primary test."""
from seating_diagnose import (T, OUT, sys, np, load, read, save, sha, contact_demand, force_cone, bowl,
                              analytic_normal, ray_tree, cast_first, aperture, H, MU, SCALE, linprog)
from com_margin import box_margin
from ray_lift import curve


def primal(G, b, nominal):
    assert nominal['status'] == 'feasible' and nominal['beta'] > 0
    # min 1^T x, Gx=b, x>=0. Its six-variable dual is max y^T b, G^T y<=1.
    # Take the primal witness from the shadow prices and check every equilibrium equation.
    sol = linprog(-SCALE*b, A_ub=G.T*SCALE, b_ub=np.ones(G.shape[1]), bounds=(None,None),
                  method='highs-ds', options=dict(threads=1, presolve=False, maxiter=10000,
                       time_limit=10., primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
    assert sol.success, sol.message
    coeff = -sol.ineqlin.marginals
    active = np.flatnonzero(coeff)
    residual = float(np.max(np.abs((G @ coeff - b)*SCALE)))
    cost = float(coeff.sum())
    assert coeff.min() >= -1e-9 and cost <= 5. and residual < 2e-7
    assert abs(cost + sol.fun) < 2e-7 and abs(cost - nominal['required_normal_mg']) < 2e-7
    assert np.max(G.T @ (sol.x*SCALE)) < 1.+2e-7
    return dict(frame=nominal['frame'], scaled_residual=residual, normal_mg=cost,
                active_columns=active.tolist(), coefficients=coeff[active].tolist())


def check_cone(p, normal, center, demands):
    assert p.shape == normal.shape and len(p) > 0
    G = force_cone([(p, normal)], center, MU, count=12)
    rows = [box_margin(G, b, budget=5.) for b in demands]
    bad = [i for i, r in enumerate(rows, 30) if r['status'] != 'feasible']
    result = dict(infeasible=bad, unique_locations_1e8=int(len(np.unique(p.round(8), axis=0))),
                  points_W=p.tolist(), normals=normal.tolist(), frames=rows)
    if not bad:
        result.update(peak_mg=max(r['required_normal_mg'] for r in rows),
                      min_radius_W=min(r['radius_W'] for r in rows))
    return result


def verify(sid, label, target):
    base = OUT / label / (sid+'_spoon')
    src = T / 'click/inputs' / sid
    target.mkdir(parents=True)
    data = read(base/'validated.json')
    assert data['control_sha256'] == sha(base/'control.npz')
    assert data['motion_sha256'] == sha(base/'motion.npz')
    assert data['input_sha256'] == {f:sha(src/f) for f in ('scene.npz', 'surface.npz')}
    force = read(base/'force_after.json')
    prior = read(T/'ray_click1'/(sid+'_spoon')/'force_before.json')
    assert prior == read(base/'force_before.json')
    assert force['mu'] == MU and force['h_W'] == H and force['budget_mg'] == 5.
    assert force['thin'] == 13 and force['rays_per_contact'] == 12 and not force['infeasible']
    x, F, m = load(src/'scene.npz'), load(src/'surface.npz'), load(base/'motion.npz')
    W = float(x['W'])
    cam = dict(kind='spoon', axes=x['plate'][:3,:3], W=W, food=F)
    tool = dict(vertices=m['tool_vertices'][30], faces=m['tool_faces'])
    P, M = m['poses_camera'][30:], m['material_poses_camera'][30:]
    path = curve(cam, m, read(base/'withdraw.json'))
    path(np.linspace(0., 1., 61), np.zeros(3))
    C, demands, cloud = contact_demand(cam, tool, P, M, .25, thin=13)
    assert np.array_equal(demands, np.array([r['demand'] for r in force['frames']]))
    contacts = bowl(cloud, tool, W, H)
    G = force_cone(contacts, C, MU, count=12)
    rows = [primal(G, b, ref) for b,ref in zip(demands, force['frames'], strict=True)]
    assert len(rows) == 35
    save(target/'primal.json', dict(motion_sha256=data['motion_sha256'], center_tool_W=C.tolist(),
          contact_points_W=contacts[0][0].tolist(), normals=contacts[0][1].tolist(),
          layout='12 successive friction rays per point. Coefficients in mg, zero elsewhere.',
          frames=rows, max_residual=max(r['scaled_residual'] for r in rows)))
    print('primal', sid, len(rows), 'max residual', max(r['scaled_residual'] for r in rows), flush=True)

    # Intersections were computed in the audit with an inclusive threshold.
    # Retain points strictly inside H and independently intersect vertical rays again.
    regions = read(base/'contact_polygons.json')['patches']
    vertices = np.vstack([q['points_W'] for q in regions])
    normal = np.vstack([np.tile(q['facet_normal'], (len(q['points_W']),1)) for q in regions])
    steel = tool['vertices']/W
    tree = ray_tree(dict(vertices_source=steel, faces=tool['faces']))
    assert aperture(vertices).max() < np.cos(np.pi/48)
    origin = vertices.copy()
    origin[:, 2] = steel[:, 2].max()+.1
    directions = np.tile([0., 0., -1.], (len(vertices),1))
    gap = vertices[:, 2]-origin[:, 2]+cast_first(origin,directions,*tree,1.e-6)
    assert gap.min() > -1e-8 and gap.max() <= H+1e-9
    results = {}
    for h, band in [(H,'nominal_band'), (1e-8, 'numerical_touch')]:
        active = gap < h
        assert np.any(active)
        for normals, model in ((normal,'facets'), (analytic_normal(vertices),'analytic')):
            key = band+'_'+model
            result = check_cone(vertices[active], normals[active], C, demands)
            result.update(h_W=h, max_gap_W=float(gap[active].max()))
            print(sid, key, 'locations', result['unique_locations_1e8'], 'rejected', len(result['infeasible']),
                  'peak mg', result.get('peak_mg'), 'minimum radius W', result.get('min_radius_W'), flush=True)
            results[key] = result
    save(target/'supplement.json', dict(motion_sha256=data['motion_sha256'], mu=MU, budget=5.,
         definition='Exact overlap vertices strictly within the indicated band, two normal choices. Diagnostic only.',
         tests=results))


if __name__ == '__main__':
    assert len(sys.argv) == 4 and all(arg.isalnum() for arg in sys.argv[1:])
    verify(sys.argv[2], sys.argv[1], OUT/sys.argv[3]/(sys.argv[2]+'_spoon'))
