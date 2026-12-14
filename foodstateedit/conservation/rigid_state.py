"""A persistent removed solid, source-photo coordinates, and one rigid pose.

The solid is a collection of disjoint height-grid columns. Its terraced surface
is a geometric approximation, not a recovered smooth food surface. Volumes are
computed on actual triangles, independently of the planner's volume receipt.
"""
import hashlib

import numpy as np
from PIL import Image


def triangle_volume(vertices, faces):
    vertices = np.asarray(vertices, float)
    # A nearby origin avoids cancellation in camera coordinates.
    origin = vertices.mean(0)
    a, b, c = (vertices[np.asarray(faces)[:, i]] - origin for i in range(3))
    return float(abs(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.))


def rigid_payload(grid, plan, plate_axes, plate_point, K, transform):
    """Materialize precisely the columns subtracted by plan['delta'].

    Top UVs are source-camera pixel coordinates; sides have separate inferred
    colours. No pose solving or resizing occurs here: the stored experiment
    pose is applied unchanged. Oversized rigid pieces are not clipped.
    """
    if plan['motion'] != 'rigid':
        raise ValueError('rigid_payload requires a rigid plan')
    T = np.asarray(transform, float)
    if not (np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6)
            and np.allclose(T[3], [0, 0, 0, 1])):
        raise ValueError('payload transform must be SE(3), without scaling')
    axes = np.asarray(plate_axes, float).copy()
    if np.dot(axes[:, 2], grid.meta['normal']) < 0:
        axes[:, 1:] *= -1
    y, x = np.nonzero((plan['delta'] > 0) & grid.food)
    if not len(x):
        raise ValueError('the selected removed solid is empty')
    X, Y = grid.coords()
    top, bottom = grid.height[y, x], plan['height_after'][y, x]
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * grid.cell
    xy = np.stack([X[y, x], Y[y, x]], -1)[:, None, :] + corners
    upper = np.concatenate([xy, np.broadcast_to(top[:, None, None], (len(x), 4, 1))], -1)
    lower = np.concatenate([xy, np.broadcast_to(bottom[:, None, None], (len(x), 4, 1))], -1)
    local = np.concatenate([lower, upper], 1).reshape(-1, 3)
    vertices = local @ axes.T + np.asarray(plate_point)
    box_faces = np.array([[4, 5, 6], [4, 6, 7], [0, 2, 1], [0, 3, 2],
                          [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                          [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    faces = (box_faces[None] + 8 * np.arange(len(x))[:, None, None]).reshape(-1, 3)
    observed_faces = np.tile(np.arange(12) < 2, len(x))
    projected = vertices @ np.asarray(K).T
    uv = projected[:, :2] / projected[:, 2:]
    colors = (np.repeat(grid.color[y, x], 8, axis=0) if grid.color is not None
              else np.full(vertices.shape, 127.))
    colors = colors * np.tile([.62] * 4 + [.9] * 4, len(x))[:, None]
    moved = vertices @ T[:3, :3].T + T[:3, 3]
    before, after = triangle_volume(vertices, faces), triangle_volume(moved, faces)
    digest = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
    return dict(vertices_source=vertices, faces=faces, source_uv=uv,
                observed_faces=observed_faces, bottom_faces=np.tile((np.arange(12)>=2)&(np.arange(12)<4),len(x)),
                top_source=vertices.reshape(-1,8,3)[:,4:].reshape(-1,3),
                underside_source=vertices.reshape(-1,8,3)[:,:4].reshape(-1,3),
                colors=colors.astype(np.float32), transform=T,
                record=dict(entity_sha256=digest, columns=int(len(x)),
                            removed_mesh_volume=before, carried_mesh_volume=after,
                            relative_pose_volume_gap=abs(after-before)/max(before, 1e-12),
                            planner_volume=float(plan['removed_volume']),
                            relative_mesh_planner_gap=abs(before-plan['removed_volume'])/max(before, 1e-12),
                            representation='Disjoint closed grid columns, no rescaling or capacity truncation',
                            appearance='Observed top: source-camera texture coordinates; sides: inferred colour',
                            limitations=['Terraced height-grid geometry; no hidden-surface reconstruction',
                                         'Fixed old pose: new contact and support must be rechecked']))


def save_payload(path, payload):
    np.savez_compressed(path, **{k: v for k, v in payload.items() if k != 'record'})


def stored_payload(geometry, source, taken):
    """Recover the existing closed_patch vertex/pixel ordering for the control.

    PLY loses the texture material, but this pipeline stores top vertices in
    np.nonzero(selected) order and the matching bottom vertices after them.
    Refuse another topology rather than fabricate a UV correspondence.
    """
    import trimesh
    mesh = trimesh.load(geometry/'lifted_food.ply', process=False, force='mesh')
    T = np.load(geometry/'geometry.npz')['transform']
    vertices = (mesh.vertices-T[:3, 3]) @ T[:3, :3]
    y, x = np.nonzero(taken)
    n = len(x)
    if len(vertices) != 2*n:
        raise ValueError('Stored mesh does not have the original closed_patch pixel ordering')
    uv = np.tile(np.c_[x+.5, y+.5], (2, 1))
    rgb = source[y, x].astype(float)
    before, after = triangle_volume(vertices,mesh.faces), triangle_volume(mesh.vertices,mesh.faces)
    digest=hashlib.sha256(vertices.tobytes()+mesh.faces.tobytes()).hexdigest()
    return dict(vertices_source=vertices, faces=mesh.faces, transform=T,
                source_uv=uv, observed_faces=(mesh.faces < n).all(-1),
                bottom_faces=(mesh.faces>=n).all(-1), top_source=vertices[:n], underside_source=vertices[n:],
                colors=np.concatenate([rgb*.9, rgb*.62]),
                record=dict(entity_sha256=digest,removed_mesh_volume=before,carried_mesh_volume=after,
                            relative_pose_volume_gap=abs(after-before)/max(before,1e-12),
                            representation='Existing closed_patch mesh is the canonical rigid removed solid',
                            appearance='Original closed_patch top-vertex/pixel ordering restored from source mask',
                            limitations=['Existing inferred hidden surface and support, not a measured solid',
                                         'Reusing an existing rigid construction is not a new visual improvement']))


def payload_bite(payload, source):
    """Adapter for build_whole_bite_lift's existing photographic renderer."""
    import trimesh
    vertices, faces = payload['vertices_source'], payload['faces']
    observed=payload['observed_faces']
    bottom=payload['bottom_faces']
    uv = payload['source_uv'] / np.array([source.shape[1], source.shape[0]])
    uv[:, 1] = 1-uv[:, 1]
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(source),
                    baseColorFactor=[1., 1., 1., 1.], metallicFactor=0., roughnessFactor=1., doubleSided=True)
    top = trimesh.Trimesh(vertices, faces[observed], process=False)
    top.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    def colored(selected):
        m = trimesh.Trimesh(vertices, faces[selected], process=False)
        m.visual.vertex_colors = np.uint8(np.clip(payload['colors'], 0, 255))
        return m
    return dict(top=top, side=colored(~(observed|bottom)), bottom=colored(bottom),
                complete=colored(np.ones(len(faces), bool)),
                points=payload['top_source'], low=payload['underside_source'])


def render_payload(payload, source, K, width, height, delta_pose=None):
    from foodstateedit.video.control_renderer import rasterize, transform_vertices
    T = payload['transform']
    if delta_pose is not None:
        T = np.asarray(delta_pose) @ T
    vertices = transform_vertices(payload['vertices_source'], T)
    observed = payload['observed_faces']
    rgb, depth = rasterize(vertices, payload['faces'][~observed], payload['colors'], K, width, height)
    # A payload may carry its own texture (source photo + quilted grain atlas below it, r5); its
    # top-left block is the native source photo, so photo UVs stay valid.
    texture = payload['texture'] if 'texture' in payload else source
    top_rgb, top_depth = rasterize(vertices, payload['faces'][observed], payload['colors'], K, width, height,
                                   uv=payload['source_uv'], texture=texture)
    top_visible = top_depth <= depth
    rgb[top_visible] = top_rgb[top_visible]
    return rgb, np.minimum(depth, top_depth), top_visible & np.isfinite(top_depth)


def fixed_pose_support(payload, spoon_info):
    """Geometric screen for the unchanged spoon, not a dynamics certificate."""
    from foodstateedit.video.control_renderer import transform_vertices
    v = transform_vertices(payload['underside_source'], payload['transform'])
    axes = np.asarray(spoon_info['bowl_axes_camera'])
    center = np.asarray(spoon_info['bowl_center_camera'])
    a, b = spoon_info['radius_ab']
    q = (v-center) @ axes
    r2 = (q[:, 0]/a)**2 + (q[:, 1]/b)**2
    inside = r2 < 1
    gap = q[inside, 2] - spoon_info['bowl_curvature_height'] * r2[inside]
    penetration = float(max(0., -gap.min())) if len(gap) else None
    near = inside & (np.abs(q[:, 2]-spoon_info['bowl_curvature_height']*r2) <= .03*b)
    return dict(underside_inside_fraction=float(inside.mean()),
                minimum_gap=float(gap.min()) if len(gap) else None,
                penetration=penetration, contact_vertices=int(near.sum()), tolerance=.03*b,
                eligible_for_generation=bool(len(gap) and penetration <= .03*b and near.any()),
                note='Parabolic bowl contact screen only; no new stability simulation')
