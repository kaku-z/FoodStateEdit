"""Replan a spoon from the scene. Reject a binding that cannot carry the 35 measured loads."""
from seating_diagnose import (OUT, T, np, sys, cv2, measure, save, load, sha, read, inspect, aperture, apply)
from seating_search import Tilt
from seating_sweep import Sweep
from resolve_spoon import (prepare, emit, transfer, camera_model, calibrated_scene, withdraw, chromatic_scale,
                           seats, neighbour_points, avoid, glide, spoon_shell, verify, balance)
from run_pickup_scene import validate
from com_margin import saved
from foodstateedit.utensils.swept_spoon import separation_cam


def force(cam, tool, at, file):
    states = [at(i/2.) for i in range(30, 65)]
    assert all(t[0] is tool for t in states)
    P, M = [np.stack([s[k] for s in states]) for k in (1, 2)]
    report = measure(cam, tool, P, M, budget=5., h=.0005, mu=.4)
    save(file, report)
    print(file.name, 'infeasible', len(report['infeasible']), 'of 35', 'radius_W',
          report['radius_W'], 'mg', report['peak_required_normal_mg'], flush=True)
    return report, P, M


def check_path(cam, tool, at, sweep, folder):
    # Insertion keeps all 721 initial neighbour tests and 337/673 support tests.
    # Check both full meshes vs neighbour columns from entry to withdrawal as well.
    grid = np.linspace(0., 32., 1025)
    values = sweep.audit(at, grid, folder/'full_sweep.json')
    assert np.min(values[:, :2]) > .0005
    assert values[:, 2].min() > 0 and values[:, 3].min() >= -1.e-7
    assert values[grid >= 15., 4].min() >= 17. and values[-1, 4] >= 18.
    # Recompute the final path between frames wherever a neighbour is close.
    gaps = values[:, :2].min(1)
    close = np.flatnonzero((grid[:-1] >= 15.) & (np.minimum(gaps[:-1],gaps[1:]) < .012))
    fine = (grid[close,None] + np.arange(1,32)[None,:]/1024.).ravel()
    if len(fine):
        detail = sweep.audit(at, fine, folder/'lift_close_approach.json')
        assert detail[:,:2].min() > .0005 and detail[:,2].min() > 0.
        assert detail[:,3].min() >= -1.e-7 and detail[:,4].min() >= 17.
    # The binding is rigid after 14. A single relative-mesh test then suffices.
    gap = separation_cam(cam, tool)
    times = grid[grid <= 14.]
    dz = np.array([gap(*at(t)[1:])[0] for t in times])
    assert np.all(np.isfinite(dz) | np.isneginf(dz))
    save(folder/'food_spoon_sweep.json', dict(t12=times.tolist(), peak_interference_W=float(dz.max()),
         signed_overlap_W=[float(x) if np.isfinite(x) else None for x in dz]))
    assert dz.max() < 1e-8 and abs(dz[-1]) < 1e-8, (dz.max(), times[dz.argmax()])
    print('maximum food-spoon overlap', dz.max(), flush=True)


def plan(src, out, *, settle_all=False):
    keys, x, s, target = prepare(src, 'spoon', out)
    camera = calibrated_scene(s, dict(target=target), x['photo'], x['support'])
    placements = seats(camera, s)
    tr, fit = transfer(**s, check_stroke=True, placements=placements)
    save(out/'initial.json', fit)
    cam = camera_model(s, dict(target=target), tr, x['photo'], x['support'])
    assert np.array_equal(cam['target'], x['target'])
    tool, cam['tool_normals'] = spoon_shell(cam['W'])
    points = neighbour_points(cam, s)
    sweep = Sweep(cam, tool, points)

    def poses(camera, mesh):
        path, info = avoid(camera, mesh, points)
        save(out/'neighbours.json', info)
        return path

    old, stats = glide(cam, tool, path=poses)
    save(out/'nominal_glide.json', stats)
    nominal = verify(cam, tool, old)
    save(out/'nominal_support.json', nominal)
    print('initial seat', nominal['stats'], flush=True)
    assert nominal['stats']['min_gap_W'] > -1.e-8
    distance = cv2.resize(x['distance'], (640,480))*5/3
    first, initial = withdraw(cam, old, distance)
    save(out/'initial_withdraw.json', initial)
    before, _, _ = force(cam, tool, first, out/'force_before.json')
    # The default preserves an admissible binding. 'settle' instead minimizes
    # potential on every scene, including admissible but single-point seats.
    if before['infeasible'] or settle_all:
        solver = Tilt(cam, tool, old(7.)[1])
        _, P, M = old(14.)
        end, dg = solver.solve(P, M, out)
        start = solver.blend(old, stats['start_contact'], dg)
        assert np.max(abs(start(14.)[2]-end)) < 1.e-9
    else:
        assert before['radius_W'] > 0. and before['peak_required_normal_mg'] <= 5.
        start = old
        save(out/'seat.json', dict(reason='All 35 nominal wrenches feasible. No tilt change required.',
                                   delta_slope=[0., 0.], change_deg=0., matrix_delta_l1=0.))

    engage, trace = balance(cam, tool, start, stats['start_contact'])
    save(out/'projection.json', trace)
    support = verify(cam, tool, engage)
    save(out/'solid_support.json', support)
    print('final seat', support['stats'], flush=True)
    assert support['stats']['min_gap_W'] > -1.e-8 and support['stats']['unsupported'] == 0
    seat = engage(14.)
    link = np.linalg.solve(seat[1], seat[2])
    extent = aperture(apply(link, cam['food']['vertices_source']) / cam['W'])
    assert np.max(extent) < 1.
    save(out/'engage.json', dict(start_contact=stats['start_contact'], joint=link.tolist(),
                                 max_radius=float(extent.max()), support=support['stats'],
                                 terminal_correction=read(out/'seat.json'), projection=trace))
    motion, record = withdraw(cam, engage, distance)
    save(out/'candidate_withdraw.json', record)
    path, final = sweep.choose(motion, record, out)
    save(out/'withdraw.json', final)
    result, P, M = force(cam, tool, path, out/'force_after.json')
    assert not result['infeasible'] and result['radius_W'] > 0.
    assert result['peak_required_normal_mg'] <= 5. and len(result['frames']) == 35
    assert np.max(abs(np.linalg.solve(P, M)-link)) < 1e-8
    inspect(cam, tool, P, M, support, out)
    check_path(cam, tool, path, sweep, out)
    checked, _ = validate([path(i/2.) for i in range(65)], cam)

    def sample(camera, t):
        assert camera is cam
        return path(t)
    emit(cam, keys, x, out, sample, final, profile=chromatic_scale, unseen=s['state'])
    values = load(out/'motion.npz')
    assert checked.keys() == values.keys() and all(np.array_equal(checked[k], values[k]) for k in values)
    archive = saved(src, out)
    assert all(archive[k] == v for k,v in result.items())
    complete = read(out/'complete.json')
    assert complete['control_sha256'] == sha(out/'control.npz') and complete['request'] == keys
    assert complete['lift'] == final and complete['relative_volume_error'] < 1e-8
    control = load(out/'control.npz')
    assert control['xor'].shape == (65,480,640,3) and control['labels'].shape == (65,480,640)
    assert control['xor'].dtype == control['labels'].dtype == np.uint8
    assert np.array_equal(control['xor'][0], x['photo']) and np.array_equal(control['labels'][0], x['target'])
    save(out/'validated.json', dict(control_sha256=complete['control_sha256'], motion_sha256=archive['motion_sha256'],
         input_sha256=keys, min_radius_W=result['radius_W'], max_normal_mg=result['peak_required_normal_mg'],
         relative_volume_error=complete['relative_volume_error'], frames_checked=len(archive['frames'])))
    print('fully validated', out, flush=True)


if __name__ == '__main__':
    assert len(sys.argv) in (3,4) and sys.argv[1].isalnum() and sys.argv[2].isalnum()
    assert sys.argv[3:] in ([],['settle'])
    plan(T/'click/inputs'/sys.argv[2], OUT/sys.argv[1]/(sys.argv[2]+'_spoon'), settle_all=bool(sys.argv[3:]))
