"""Select a pre-render receiver under the projected moving geometry. No RGB or video input."""
import cv2
import numpy as np


def receiver_at(cam, old, new, index, pose_at):
    """Return a clean receiver *before* calling native_pickup.frame for this frame.

    The two input receivers are static. Only the exposed part of the original mask
    can use the new one. Match the 2x native label sample. Its compositor already
    integrates fractional coverage and the optical PSF.
    """
    from foodstateedit.video.contour_render import raster_depth_normal
    from foodstateedit.utensils.natural_motion import apply
    assert 0 <= index <= 64 and int(index) == index
    m = cam['target']
    assert m.shape == (480,640) and m.dtype == bool
    assert old.dtype == new.dtype == np.float32 and old.shape == new.shape == (480,640,3)
    assert 0 < float(cam['psf']) < 1.5 and np.array_equal(old[~m], new[~m])
    if index <= 30:
        return old
    mesh, P, M = pose_at(cam, index/2.)
    assert P.shape == M.shape == (4,4) and np.isfinite(P).all() and np.isfinite(M).all()
    y, x = np.where(m)
    i, j = max(0,int(y.min())-6), max(0,int(x.min())-6)
    h = min(480,int(y.max())+7)-i
    w = min(640,int(x.max())+7)-j
    K = np.array([[2.,0.,-2.*j],[0.,2.,-2.*i],[0.,0.,1.]]) @ cam['K']
    blocked = np.zeros((2*h,2*w),bool)
    for pose, verts, faces in [(M,cam['food']['vertices_source'],cam['food']['faces']),
                               (P,mesh['vertices'],mesh['faces'])]:
        z = raster_depth_normal(apply(pose,verts),faces,K,2*w,2*h)[0]
        assert z.shape == blocked.shape and not np.isnan(z).any()
        blocked |= np.isfinite(z)
    if not blocked.any():
        return new
    occupied = cv2.resize(blocked.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST_EXACT)>0
    open_cell = ~occupied[y-i,x-j]
    result = old.copy()
    result[y[open_cell],x[open_cell]] = new[y[open_cell],x[open_cell]]
    assert np.array_equal(result[i:i+h,j:j+w][occupied],old[i:i+h,j:j+w][occupied])
    return result

