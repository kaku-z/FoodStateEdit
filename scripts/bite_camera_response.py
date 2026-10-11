"""Fit a modest edge-spread approximation from the actual input photograph."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def fit_edge_spread(rgb,mask):
    image=np.asarray(rgb,dtype=float);inside=distance_transform_edt(mask);outside=distance_transform_edt(~mask)
    _,fi=distance_transform_edt(~(inside>4),return_indices=True)
    _,bi=distance_transform_edt(~(outside>5),return_indices=True)
    foreground=image[fi[0],fi[1]];background=image[bi[0],bi[1]];difference=foreground-background
    band=(inside+outside<4)&(np.linalg.norm(difference,axis=-1)>60)
    alpha=np.clip(((image-background)*difference).sum(-1)/np.maximum(1,(difference*difference).sum(-1)),0,1)
    scores=[]
    for sigma in np.arange(.3,2.41,.2):
        error=np.sort(np.abs(gaussian_filter(mask.astype(float),sigma)-alpha)[band])
        scores.append((float(sigma),float(error[:max(1,int(.8*len(error)))].mean())))
    sigma,error=min(scores,key=lambda item:item[1])
    return sigma,dict(sigma_pixels=sigma,trimmed_alpha_error=error,edge_pixels=int(band.sum()),
        method='Colour-line edge alpha, Gaussian spread fit on the lowest-error 80% of high-contrast boundary pixels',
        limitation='Approximate image-space edge response; segmentation and food shadow can bias the fit.')


def match_camera(source,source_mask,generated,foreground,scene_mask=None):
    desired,source_fit=fit_edge_spread(source,source_mask)
    scene_fit=None
    if scene_mask is not None:
        scene_sigma,scene_fit=fit_edge_spread(source,scene_mask)
        # Physical boundary roughness can broaden a food edge. The sharper of
        # two photographed supports supplies the camera's minimum edge spread.
        desired=min(desired,scene_sigma)
    existing,target_fit=fit_edge_spread(generated,foreground)
    extra=float(np.sqrt(max(0,desired*desired-existing*existing)))
    output=gaussian_filter(generated.astype(float),(extra,extra,0)) if extra>.05 else generated.astype(float)
    return output,dict(source=source_fit,scene=scene_fit,selected_sigma_pixels=desired,generated=target_fit,additional_sigma_pixels=extra,
        application='Applied only through the final foreground blend; original background pixels are preserved.')
