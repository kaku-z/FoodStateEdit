"""Ray intersections for continuous fork insertion."""
import numpy as np


def prong_profile(vertices, faces, tips):
    """Section depths and the nearest previous exit behind each physical tine tip."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    e, f = b-a, c-a
    det = e[:, 1]*f[:, 2]-e[:, 2]*f[:, 1]
    hit_faces = np.abs(det) > 1e-12
    a, e, f, det = a[hit_faces], e[hit_faces], f[hit_faces], det[hit_faces]
    result = []
    exits = []
    for x, y, z in tips:
        u = ((y-a[:, 1])*f[:, 2]-(z-a[:, 2])*f[:, 1])/det
        v = (e[:, 1]*(z-a[:, 2])-e[:, 2]*(y-a[:, 1]))/det
        hit = (u >= -1e-8)&(v >= -1e-8)&(u+v <= 1+1e-8)
        xs = np.sort(a[hit, 0]+u[hit]*e[hit, 0]+v[hit]*f[hit, 0])
        xs = xs[np.r_[True, np.diff(xs)>1e-7]] if len(xs) else xs
        assert len(xs)%2 == 0, f'Odd number of distinct fork section intersections at {(x,y,z)}'
        exits.append(x-xs[1::2][xs[1::2]<x].max(initial=-np.inf))
        inside = (xs[::2] <= x)&(x <= xs[1::2])
        assert inside.sum() <= 1
        result.append(float(x-xs[::2][inside][0]) if inside.any() else 0.)
    return result,np.array(exits)
