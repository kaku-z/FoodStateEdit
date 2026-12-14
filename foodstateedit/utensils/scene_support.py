"""Local support-plane fitting from photographed, visible plate depth."""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt


def fit_visible_plate(depth, intrinsics, plate_mask, food_mask, selected, old_axes, plate_width):
    visible = plate_mask & ~binary_dilation(food_mask, iterations=2) & np.isfinite(depth) & (depth > 0)
    yy, xx = np.nonzero(visible)
    if len(xx) < 50:
        raise ValueError('Insufficient visible plate depth for local support fitting')
    distance = distance_transform_edt(~selected)
    nearest = np.argsort(distance[yy, xx])[:2500]
    yy, xx = yy[nearest], xx[nearest]
    points = (np.c_[xx + .5, yy + .5, np.ones(len(xx))] @ np.linalg.inv(intrinsics).T) * depth[yy, xx, None]
    rng = np.random.default_rng(11)
    best, inliers = -1, None
    threshold = .008 * plate_width
    for _ in range(128):
        p = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        normal /= max(np.linalg.norm(normal), 1e-12)
        keep = np.abs((points - p[0]) @ normal) < threshold
        if keep.sum() > best:
            best, inliers = int(keep.sum()), keep
    support = points[inliers]
    point = support.mean(0)
    _, _, vectors = np.linalg.svd(support - point, full_matrices=False)
    normal = vectors[-1]
    if normal @ point > 0:
        normal = -normal  # the food side faces the camera
    e1 = old_axes[:, 0] - normal * (normal @ old_axes[:, 0])
    e1 /= np.linalg.norm(e1)
    axes = np.column_stack([e1, np.cross(normal, e1), normal])
    y, x = np.nonzero(selected)
    food_points = (np.c_[x + .5, y + .5, np.ones(len(x))] @ np.linalg.inv(intrinsics).T) * depth[y, x, None]
    height = (food_points - point) @ normal
    record = dict(method='nearest visible plate, fixed-seed RANSAC then SVD; no food pixels fitted',
                  plate_samples=len(points), inliers=best, threshold_over_plate_width=.008,
                  selected_height_quantiles=np.quantile(height, [0, .1, .5, .9, 1]).tolist(),
                  selected_positive_fraction=float((height > 0).mean()),
                  limitation='Monocular depth support hypothesis, not measured calibration')
    return point, axes, record
