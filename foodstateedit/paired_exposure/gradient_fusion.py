"""Gradient-domain removal fusion with a deliberately untrusted seam collar.

This is a Poisson-compositing adaptation, not a learned geometry model. It uses
only the proposed replacement inside the operation mask and observed source
outside the removed-food footprint. Absolute interior RGB is free to move.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


class GradientFusion:
    def __init__(self, operation, removed_food, collar=8., screening=0.):
        self.mask = np.asarray(operation, bool)
        self.y, self.x = np.nonzero(self.mask)
        n = len(self.y)
        ids = np.full(self.mask.shape, -1, np.int32)
        ids[self.mask] = np.arange(n)
        distance = distance_transform_edt(self.mask)
        t = np.clip((distance-collar)/collar, 0, 1)
        self.trust = t*t*(3-2*t)
        self.safe_source = ~binary_dilation(removed_food, iterations=max(1, round(collar/4)))
        self.screening = screening
        self.edges = []
        degree = np.zeros(n)
        rows, cols, values = [], [], []
        h, w = self.mask.shape
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = self.y+dy, self.x+dx
            valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            at = np.flatnonzero(valid)
            ny, nx = ny[valid], nx[valid]
            neighbor = ids[ny, nx]
            inner = neighbor >= 0
            degree[at] += 1
            rows.append(at[inner]); cols.append(neighbor[inner])
            values.append(-np.ones(inner.sum()))
            self.edges.append((at, ny, nx, inner))
        rows.append(np.arange(n)); cols.append(np.arange(n)); values.append(degree+screening)
        matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(n, n)).tocsc()
        self.solve = splu(matrix).solve

    def __call__(self, source, proposal, mode='edge_select', detail_prior=None, boundary_keep=None):
        """Fuse an aligned proposal; no paired target argument is required.

        edge_select (default) uses the smaller gradient in the suspect collar,
        excluding source gradients touching removed food. vanilla, routed and
        free_collar are ablations. neural_band blends prior and neural gradients.
        boundary_keep marks real material boundaries, e.g. retained food. Their
        proposal contrast must survive; treating them as seams bleeds color.
        Proposal exterior is ignored except explicitly marked material borders.
        """
        source = source.astype(np.float64)
        proposal = proposal.astype(np.float64)
        if mode in ['vanilla', 'edge_select', 'neural_band']:
            nearest = distance_transform_edt(~self.mask, return_distances=False, return_indices=True)
            extended = proposal[tuple(nearest)]
            if boundary_keep is not None:
                extended[boundary_keep & ~self.mask] = proposal[boundary_keep & ~self.mask]
            proposal = extended
        rhs = self.screening*proposal[self.y, self.x]
        for at, ny, nx, inner in self.edges:
            y, x = self.y[at], self.x[at]
            gradient = proposal[y, x]-proposal[ny, nx]
            if mode == 'neural_band':
                t = np.minimum(self.trust[y, x], self.trust[ny, nx])
                prior_gradient = detail_prior[y, x].astype(float)-detail_prior[ny, nx].astype(float)
                gradient = t[:, None]*prior_gradient + (1-t[:, None])*gradient
            if mode == 'edge_select':
                t = np.minimum(self.trust[y, x], self.trust[ny, nx])
                observed_gradient = source[y, x]-source[ny, nx]
                use_observed = (np.linalg.norm(observed_gradient, axis=1) < np.linalg.norm(gradient, axis=1))
                use_observed &= self.safe_source[y, x] & self.safe_source[ny, nx]
                if boundary_keep is not None:
                    use_observed &= ~(boundary_keep[ny, nx] & ~inner)
                seam_gradient = np.where(use_observed[:, None], observed_gradient, gradient)
                gradient = t[:, None]*gradient + (1-t[:, None])*seam_gradient
            if mode in ['routed', 'free_collar']:
                t = np.minimum(self.trust[y, x], self.trust[ny, nx])
                safe = self.safe_source[y, x] & self.safe_source[ny, nx]
                if mode == 'free_collar':
                    safe = np.zeros_like(safe)
                gradient = t[:, None]*gradient + ((1-t)*safe)[:, None]*(source[y, x]-source[ny, nx])
            rhs[at] += gradient
            rhs[at[~inner]] += source[ny[~inner], nx[~inner]]
        solution = self.solve(rhs)
        out = source.copy()
        out[self.y, self.x] = solution
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def fit_neutral_plate(source, operation, removed, plate=None, retained=None):
    """Restricted quadratic RGB plate prior fitted outside the action domain."""
    f=source.astype(float);h,w=operation.shape;scale=max(h,w)/640
    yy,xx=np.mgrid[:h,:w];ry,rx=np.nonzero(removed)
    u=(xx-rx.mean())/(100*scale);v=(yy-ry.mean())/(100*scale)
    basis=np.stack([np.ones_like(u),u,v,u*u,u*v,v*v],axis=-1)
    sat=(f.max(2)-f.min(2))/np.maximum(f.max(2),1)
    sample=(~operation)&(distance_transform_edt(~operation)<80*scale)&(sat<.22)&(f.max(2)>65)
    if plate is not None:sample &= plate & ~retained
    X,Y=basis[sample],f[sample];keep=np.ones(len(X),bool)
    for _ in range(5):
        coef=np.linalg.lstsq(X[keep],Y[keep],rcond=None)[0]
        residual=np.max(np.abs(X@coef-Y),axis=1)
        keep=residual<max(8.,float(np.quantile(residual,.75)))
    fit=np.clip(basis@coef,0,255)
    protected=(sat>.25)&(distance_transform_edt(~removed)>20*scale) if retained is None else retained
    out=source.copy();fill=operation&~protected
    out[fill]=np.rint(fit[fill]).astype('uint8')
    return out,dict(samples=int(keep.sum()),protected_pixels_inside_operation=int((protected&operation).sum()))


def semantic_plate_removal(source, operation, removed, plate_mask, retained_mask):
    """Source-only RGB construction on a plain convex plate, given masks.

    Convex support through visible plate and food is an image-space assumption.
    Hidden retained-food shape and occluded plate rims are NOT reconstructed.
    """
    import cv2
    retained=np.asarray(retained_mask,bool)&~removed
    support=np.asarray(plate_mask,bool)|removed|retained
    contours,_=cv2.findContours(support.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull=cv2.convexHull(max(contours,key=cv2.contourArea))
    plate=np.zeros(operation.shape,'uint8');cv2.fillConvexPoly(plate,hull,1);plate=plate.astype(bool)
    scale=max(operation.shape)/640
    radius=max(1,round(5*scale))
    dilated=cv2.dilate(removed.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))>0
    visible_rim=plate&(distance_transform_edt(plate)<5*scale)&~dilated
    domain=operation&plate&~retained&~visible_rim
    proposal,metadata=fit_neutral_plate(source,domain,removed,plate,retained)
    final=GradientFusion(domain,removed,collar=8*scale)(source,proposal,boundary_keep=retained|~plate)
    metadata.update(semantic_domain_pixels=int(domain.sum()),removal_mask_coverage=float(domain[removed].mean()),
        retained_pixels_changed=int(np.any(final!=source,axis=2)[retained].sum()))
    return dict(final=final,proposal=proposal,domain=domain,plate=plate,retained=retained,metadata=metadata)
