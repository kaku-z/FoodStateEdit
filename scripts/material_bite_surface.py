"""Observed relief with material priors and explicit monocular uncertainty."""
import numpy as np
from scipy.ndimage import gaussian_filter


def reconstruct(planar,measured,profile,extent,selected,material,prior_ratio):
    good=np.isfinite(measured)&(measured>0)&(measured<extent)
    observed=np.clip(measured/extent,.025,.85)
    if good.sum()>32:
        median=float(np.median(observed[good]));mad=float(1.4826*np.median(np.abs(observed[good]-median)))
        confidence=float(np.clip(good.mean()*(1-mad/.25),.1,.9))
    else:median=prior_ratio;mad=.15;confidence=.1
    # Preserve low-frequency visible relief, without forcing every food convex.
    field=np.zeros(selected.shape);field[selected]=np.nan_to_num(observed,nan=prior_ratio)
    smooth=gaussian_filter(field,2)/np.maximum(gaussian_filter(selected.astype(float),2),1e-5)
    # A narrow cut's longest axis is not its thickness reference. Monocular
    # height also includes support-plane bias, which a low local MAD cannot detect.
    centered=planar[:,:2]-np.median(planar[:,:2],axis=0)
    _,vectors=np.linalg.eigh(np.cov(centered.T))
    span=np.ptp(centered@vectors,axis=0)
    short_width=float(np.clip(span.min(),.20*extent,extent))
    prior_height=prior_ratio*short_width/extent
    depth_weight=min(confidence,.35)
    ratio=float(np.clip(depth_weight*median+(1-depth_weight)*prior_height,
                       .65*prior_height,1.5*prior_height))
    relief=np.clip(smooth[selected]-median,-.4*ratio,.4*ratio)
    if material in ['granular','strands','cohesive_paste']:
        mound=ratio*(.30+.70*profile)
        height=mound+.25*relief
    else:
        prior=ratio*(.65+.35*profile)
        height=prior+depth_weight*relief
    height=np.clip(height,.025,.8)*extent
    uncertainty=max(.035,(1-confidence)*.20+mad*.3)*extent
    return height,dict(method='Short-axis thickness prior with bounded relative monocular relief',
        material=material,depth_confidence=confidence,observed_height_width=median,
        depth_weight=depth_weight,short_width_in_inferred_units=short_width,
        adopted_height_width=float(ratio),thickness_interval_width=[float(max(.025,ratio-uncertainty/extent)),float(min(.8,ratio+uncertainty/extent))],
        surface_fit_residual_width=mad,unseen_surface='Inference interval, not measured ground truth')
