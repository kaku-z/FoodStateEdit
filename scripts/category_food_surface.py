"""Smooth convex visible-surface fit for a sausage portion, in plate coordinates."""
import numpy as np


def fit_visible_surface(planar,measured,profile,extent,thickness_ratio):
    xy=planar[:,:2];center=np.median(xy,axis=0);uv=(xy-center)/extent
    x,y=uv.T;design=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]
    target=np.clip(measured/extent,.04,.8)
    weight=np.maximum(.1,profile)**2
    regularizer=np.diag([0.,.02,.02,.08,.08,.08])
    coef=np.zeros(6)
    for _ in range(7):
        coef=np.linalg.solve(design.T@(design*weight[:,None])+len(x)*regularizer,
                             design.T@(target*weight))
        residual=target-design@coef
        scale=max(.025,1.4826*np.median(np.abs(residual-np.median(residual))))
        weight=np.maximum(.1,profile)**2*np.minimum(1.,1.5*scale/np.maximum(np.abs(residual),1e-6))
    # The category prior is a single convex surface, not noisy per-pixel relief.
    curvature=np.array([[2*coef[3],coef[4]],[coef[4],2*coef[5]]])
    values,vectors=np.linalg.eigh(curvature);curvature=(vectors*np.clip(values,-1.2,0))@vectors.T
    coef[1:3]=np.clip(coef[1:3],-.30,.30)
    coef[3:]=[curvature[0,0]/2,curvature[0,1],curvature[1,1]/2]
    fitted=design@coef
    center_height=np.clip(np.median(target[profile>.65]),.10,.55)
    fitted+=center_height-np.median(fitted[profile>.65])
    # Use a small fillet only at the observed boundary. A cut face may stay flat.
    fillet=np.clip(profile/.45,0,1);fillet=fillet*(2-fillet)
    heights=extent*np.maximum(.045,fitted-.05*(1-fillet))
    return heights,dict(method='Robust quadratic visible surface with nonpositive principal curvature and a narrow edge fillet',
        normalized_coefficients=coef.tolist(),center_height_over_width=float(center_height),
        median_depth_residual_over_width=float(np.median(np.abs(heights/extent-target))),
        surface_normal_noise='MoGe contributes the low-order fit, not individual visible-surface bumps',
        limitation='Convex category hypothesis, not measured 3D or recovered unseen geometry')
