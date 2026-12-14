"""CPU camera-space triangle rasterization for planned video controls."""
import numpy as np


def rasterize(vertices, faces, colors, intrinsics, width, height, uv=None, texture=None):
    vertices = np.asarray(vertices, float)
    colors = np.asarray(colors, float)
    projected = vertices @ np.asarray(intrinsics).T
    screen_uv = projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)
    depth = np.full((height, width), np.inf)
    rgb = np.zeros((height, width, 3), np.uint8)
    for face in np.asarray(faces):
        v = vertices[face]
        if np.any(v[:, 2] <= 1e-5):
            continue
        q = screen_uv[face]
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int), [width - 1, height - 1])
        if x1 < x0 or y1 < y0:
            continue
        a, b, c = q
        denominator = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denominator) < 1e-10:
            continue
        yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
        xx, yy = xx + .5, yy + .5
        u = ((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1])) / denominator
        t = ((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1])) / denominator
        bary = np.stack([u, t, 1-u-t], -1)
        weights = bary / v[:, 2]
        z = 1 / np.maximum(weights.sum(-1), 1e-12)
        region = depth[y0:y1+1, x0:x1+1]
        visible = (bary.min(-1) >= -1e-8) & (z < region)
        region[visible] = z[visible]
        if texture is None:
            color = (weights @ colors[face]) * z[..., None]
        else:
            texel = (weights @ np.asarray(uv)[face]) * z[..., None]
            # Bilinear sampling in the source photo, with perspective-correct UVs.
            tx = np.clip(texel[..., 0] - .5, 0, texture.shape[1]-1)
            ty = np.clip(texel[..., 1] - .5, 0, texture.shape[0]-1)
            ix, iy = tx.astype(int), ty.astype(int)
            jx, jy = np.minimum(ix+1, texture.shape[1]-1), np.minimum(iy+1, texture.shape[0]-1)
            fx, fy = (tx-ix)[..., None], (ty-iy)[..., None]
            color = ((texture[iy, ix]*(1-fx)+texture[iy, jx]*fx)*(1-fy)
                     +(texture[jy, ix]*(1-fx)+texture[jy, jx]*fx)*fy)
        rgb[y0:y1+1, x0:x1+1][visible] = np.uint8(np.clip(color[visible], 0, 255))
    return rgb, depth


def transform_vertices(vertices, pose):
    return np.asarray(vertices) @ pose[:3, :3].T + pose[:3, 3]
