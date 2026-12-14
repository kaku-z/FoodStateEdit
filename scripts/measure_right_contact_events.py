"""Measure contact evidence in existing right-entry motion, before binding."""
from pathlib import Path
import argparse
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foodstateedit.utensils.contact_refinement import section_hits
from foodstateedit.utensils.geometry import SpoonSpec
from foodstateedit.utensils.natural_motion import apply
from foodstateedit.video.control_bundle import ControlBundle, write_json

GAP = .004
FORK_DEPTH = .015
SPOON_COVERAGE = .80
MIN_STABLE_FRAMES = 3


def axial_depth(vertices, faces, tips):
    """Distance from front-side entry to each tip inside a closed section."""
    from foodstateedit.utensils.prong_sections import prong_profile
    return prong_profile(vertices,faces,tips)[0]


def fork_tips(tool, bind, scale):
    local = apply(np.linalg.inv(bind['poses_camera'][-1]), tool['vertices'])/scale
    front = local[local[:, 0] >= local[:, 0].max()-.001]
    order = front[front[:, 1].argsort()]
    groups = np.split(order, np.flatnonzero(np.diff(order[:, 1])>.009)+1)
    assert len(groups) == 4 and all(len(g)>=3 for g in groups), 'Expected four actual fork tip profiles'
    return np.stack([g.mean(axis=0) for g in groups])


def check_frames(bundle, path):
    meta, entity, tool, bind, state, original, geometry = bundle.scene()
    with np.load(path, allow_pickle=False) as src:
        tr = dict(src)
    scale = geometry['plate_width']
    kind = meta['utensil']
    count = bundle.info['frames']
    vertices = entity['vertices_source']
    faces = entity['faces']
    assert tr['poses_camera'].shape == tr['material_poses_camera'].shape == (count,4,4)
    assert tr['opening'].shape == (count,) and count == 97
    assert all(np.isfinite(tr[k]).all() for k in ('poses_camera','material_poses_camera','opening'))
    contact, acquire, bind_frame = (int(tr[k+'_frame']) for k in ('contact','acquire','detach'))
    assert 0 < contact <= acquire <= bind_frame < count
    if kind == 'fork':
        tips = fork_tips(tool, bind, scale)
    if kind == 'spoon':
        spec = SpoonSpec()
        bottom = np.unique(faces[entity['bottom_faces']])
    if kind == 'chopsticks':
        assert bool(tr['asymmetric_grip']) and tr['closed_gap'] > 0
    frames = []
    for f in range(bind_frame+1):
        transform = np.linalg.solve(tr['poses_camera'][f], tr['material_poses_camera'][f])
        v = apply(transform, vertices)/scale
        row = dict(frame=f)
        if kind == 'fork':
            d = axial_depth(v, faces, tips)
            ready = int(np.count_nonzero(np.asarray(d)>=FORK_DEPTH))>=2
            row['tip_depth_over_scale'] = d
        elif kind == 'spoon':
            q = v[bottom]
            rho = (q[:, 0]/spec.bowl_a)**2+(q[:, 1]/spec.bowl_b)**2
            inside = rho<1
            coverage = float(np.mean(inside))
            gap = float(np.min(q[inside, 2]-spec.bowl_c*(1-np.sqrt(1-rho[inside])))) if inside.any() else None
            ready = bool(coverage >= SPOON_COVERAGE and gap is not None and abs(gap)<=GAP)
            row.update(underside_in_bowl_fraction=coverage, min_surface_gap_over_scale=gap)
        else:
            assert kind == 'chopsticks', f'Unsupported action {kind}'
            hit = section_hits(v, faces, 0., 0.)
            if hit is None:
                gaps, alignment, ready = None, None, False
            else:
                bounds, normals = hit
                left = -.5*float(tr['closed_gap'])/scale
                right = left+tr['opening'][f]/scale
                gaps = [float(bounds[0]-left), float(right-bounds[1])]
                alignment = normals.tolist()
                ready = max(np.abs(gaps)) <= GAP
            row.update(inner_tip_gaps_over_scale=gaps, surface_normal_alignment=alignment)
        frames.append(dict(row, geometric_ready=bool(ready)))
    ready_frames = [item['frame'] for item in frames if item['geometric_ready']]
    steady = [f for f in range(len(frames)-MIN_STABLE_FRAMES+1)
              if all(item['geometric_ready'] for item in frames[f:f+MIN_STABLE_FRAMES])]
    acquired = frames[acquire]
    return dict(kind=kind,planned_contact=contact,planned_acquire=acquire,planned_bind=bind_frame,
                first_geometric_ready=ready_frames[0] if ready_frames else None,
                first_stable_ready=steady[0] if steady else None,
                planned_acquire_evidence=acquired, planned_bind_evidence=frames[-1],
                frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundles',required=True,type=Path)
    parser.add_argument('--right-motion',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    rows = {p.parent.name:check_frames(ControlBundle(args.bundles/p.parent.name),p)
            for p in sorted(args.right_motion.glob('*/trajectory.npz'))}
    assert {row['kind'] for row in rows.values()} == {'fork','spoon','chopsticks'}
    args.output.mkdir(parents=True,exist_ok=True)
    data = dict(geometric_proxy=True, normal_gap_over_scale=GAP,
                min_fork_depth_over_scale=FORK_DEPTH,min_fork_tines=2,
                min_spoon_vertex_coverage=SPOON_COVERAGE,
                min_stable_frames_before_or_at_binding=MIN_STABLE_FRAMES,cases=rows)
    write_json(args.output/'contact_evidence.json',data)
    for key, row in rows.items():
        print(key, {k:v for k,v in row.items() if k!='frames'},flush=True)


if __name__ == '__main__':
    main()

