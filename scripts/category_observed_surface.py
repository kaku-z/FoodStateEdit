"""Transport photographed surface detail and estimate only a smooth light change."""
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter


def transport_observed_surface(generated,rendered,observed,food):
    generated=np.asarray(generated,float);rendered=np.asarray(rendered,float)
    yy,xx=np.where(food);sigma=max(2.,.12*max(np.ptp(xx),np.ptp(yy)))
    weight=np.clip(distance_transform_edt(observed)/2.5,0,1)
    source_y=rendered@np.array([.2126,.7152,.0722]);target_y=generated@np.array([.2126,.7152,.0722])
    difference=np.log(target_y+8)-np.log(source_y+8)
    gain_log=gaussian_filter(difference*weight,sigma)/np.maximum(gaussian_filter(weight,sigma),1e-5)
    gain=np.exp(np.clip(gain_log,-.22,.22))
    transported=np.clip((rendered+8)*gain[...,None]-8,0,255)
    result=generated*(1-weight[...,None])+transported*weight[...,None]
    return result,dict(observed_pixels=int(observed.sum()),food_pixels=int(food.sum()),
        observed_fraction=float(observed.sum()/max(1,food.sum())),illumination_sigma_pixels=float(sigma),
        gain_bounds=[float(np.exp(-.22)),float(np.exp(.22))],
        method='Source-photo visible surface, transported through the fixed mesh; bounded smooth luminance change; inferred hidden surface stays generated',
        limitation='Observed radiance transport, not recovered intrinsic albedo or calibrated relighting')
