"""Which source pixels are exposed in the same temporal cell as the mask sample?"""
import cv2
import numpy as np


def reveal_condition(labels,footprint,bind):
    """Zero marks known RGB in Wan VACE. Only previously occupied pixels are protected."""
    n,h,w=labels.shape
    assert n==33 and h%16==w%16==0 and footprint.shape==(h,w)
    assert labels.dtype==np.uint8 and footprint.dtype==bool and footprint.any()
    assert set(np.unique(labels))=={0,1,2} and bind==15
    radius=round(w/192)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    occupied=np.stack([cv2.dilate((v!=0).astype('uint8'),kernel)!=0 for v in labels])
    free=footprint[None]&~occupied
    # Mask index read by nearest-exact for each causal VAE group (0,1:5,...).
    g=(n+3)//4
    indices=np.floor((np.arange(g)+.5)*n/g).astype(int)
    known=np.zeros((n,h,w),bool)
    for j in range(1,g):
        start=4*j-3
        end=4*j
        # Index i can precede the group. Gather all samples sharing that flag.
        t=int(indices[j])
        a,b=min(t,start),max(t,end)
        if a>bind:
            stable=free[a-1:b+1].all(axis=0)
            known[start:end+1]=stable
    # At any read index also require the entire corresponding group to be free.
    for j in range(1,g):
        a,b=4*j-3,4*j
        t=indices[j]
        known[t]&=free[a:b+1].all(axis=0)
    active=known[indices]
    assert active.sum()>0 and not known[:bind+1].any()
    assert not (known&occupied).any() and not np.any(known[:,~footprint])
    for j in range(1,g):
        assert not (active[j]&occupied[4*j-3:4*j+1]).any()
    info=dict(mask_indices=indices.tolist(),first_effective=int(np.flatnonzero(known.any((1,2)))[0]),
              protected_pixels=known.sum((1,2)).tolist(),mask_delta_elements=int(active.sum()),
              visible_fraction_at_end=float(known[-1].sum()/footprint.sum()))
    return known,info
