"""Photograph-derived highlight shoulder for generated steel, not HDR recovery."""
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt


def steel_highlight_response(source,generated,steel,plate,all_food):
    source=np.asarray(source,float);image=np.asarray(generated,float)
    luminance=source@np.array([.2126,.7152,.0722])
    neutral=np.ptp(source,axis=-1)/np.maximum(20,source.mean(-1))<.18
    support=binary_erosion(plate&~all_food,iterations=5)&neutral&(luminance>35)
    origin='visible neutral plate'
    if support.sum()<512:
        support=neutral&(luminance>35);origin='neutral surfaces in the source photograph'
    reference=float(np.quantile(luminance[support],.98))
    # A reflective surface can exceed a diffuse plate. Allow 20% headroom,
    # and bound the maximum exposure change to avoid flattening reflections.
    y=image@np.array([.2126,.7152,.0722]);observed=float(np.quantile(y[steel],.98))
    gain=max(.72,min(1.,1.2*reference/max(1,observed)))
    weight=np.clip(distance_transform_edt(steel)/2,0,1)
    result=image*(1+weight[...,None]*(gain-1))
    return result,dict(reference_luminance=reference,generated_steel_p98=observed,gain=gain,
        source=origin,reference_pixels=int(support.sum()),
        interpretation='Bounded exposure prior; scene lighting is not calibrated and specular radiance is not measured')
