"""Select a load-bearing pinch whose projected contact tolerates small image errors."""
import numpy as np
import cv2
from .equilibrium_pinch import interface
from .natural_motion import apply,project
from .support_wrench import shafts
from .balanced_pinch import shell
from ..video.contour_render import raster_depth_normal


def tolerance(cam,end):
    assert cam['kind']=='chopsticks' and len(end)>4
    evidence=interface(cam,end)
    food=cam['food']
    W,K=cam['W'],cam['K']
    tool=end[0][0]
    P,M=(np.stack([u[q] for u in end]) for q in (1,2))
    # Work in the bound tool frame. No inertial solve is needed to locate the patch.
    local=apply(np.linalg.solve(P[0],M[0]),shell(food,13))/W
    patches=shafts(local,tool,W,.001)
    centers=np.stack([q.mean(0) for q,n in patches])*W
    jaw=tool['faces'][:,0]//62
    offsets=np.arange(0.,6.01,.5)
    gain=[]
    for mesh,H,G in end:
        v=apply(G,food['vertices_source'])
        rod=apply(H,mesh['vertices'])
        uv=project(apply(H,centers),K)
        axis=uv[1]-uv[0]
        assert np.linalg.norm(axis)>1.
        axis/=np.linalg.norm(axis)
        reserve=[]
        for j,mid in enumerate(uv):
            # 2x sampling, local to the physical contact patch. Shift only the
            # diagnostic projection, never the object, tool or actual control.
            A=np.array([[2.,0,48-2*mid[0]],[0,2.,48-2*mid[1]],[0.,0.,1.]])
            z=raster_depth_normal(v,food['faces'],A@K,96,96)[0]
            g=raster_depth_normal(rod,mesh['faces'][jaw==j],A@K,96,96)[0]
            y,x=np.mgrid[:96,:96]
            core=np.isfinite(z)&((x-47.5)**2+(y-47.5)**2<32**2)
            assert core.any() and np.isfinite(g).any()
            y,x=np.nonzero(core)
            d=(2*j-1)*axis[:,None,None]*offsets[None,:,None]*2.
            coverage=cv2.remap(np.isfinite(g).astype('float32'),(x-d[0]).astype('float32'),
                               (y-d[1]).astype('float32'),cv2.INTER_LINEAR)
            shared=coverage.sum(1)/4.
            # Require at least one image pixel of intersection, continuously
            # from zero offset. A plunge through the shape is never allowed.
            stable=np.cumprod(shared>=1.)
            reserve.append(float(np.max(offsets*stable)))
        gain.append(reserve)
    margin=float(np.min(gain))
    evidence.update(clearance_px=gain,min_clearance_px=margin,
                    factor=evidence['factor']*(1.-np.exp(-margin/2.)))
    return evidence
