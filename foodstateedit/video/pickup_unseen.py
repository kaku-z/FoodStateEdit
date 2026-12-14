"""Photographic evidence for a newly exposed support and unobserved solid walls.

All fields are built before video inference. Nothing here reads decoded frames.
"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt,map_coordinates
from .native_pickup import food_radiance,unit,smooth
from .contour_render import raster_depth_normal


def patches(image,valid,size,seed):
    """Overlap-add contiguous, same-scale samples. Every read stays inside the observed material."""
    assert valid.dtype==bool and valid.sum()>120
    radius=distance_transform_edt(valid)
    # The inscribed circle bounds the square corners even at the largest patch.
    step=min(13,int(np.floor(np.quantile(radius[valid],.93)/np.sqrt(2.))))
    assert step>=2,(valid.sum(),radius.max(),step)
    donor=np.argwhere(radius>np.sqrt(2.)*step)
    assert len(donor)>10,(len(donor),step)
    row=np.arange(0,size+2*step,step)
    grid=np.stack(np.meshgrid(row,row),axis=-1).reshape(-1,2)
    rng=np.random.default_rng(seed)
    # A jittered lattice suppresses regular seams. Normalisation is per pixel.
    spread=max(1,step//3)
    starts=grid+rng.integers(0,spread+1,grid.shape)
    xy=donor[rng.integers(0,len(donor),len(starts))]
    delta=np.arange(-step,step+1)
    y=xy[:,0,None,None]+delta[None,:,None]
    x=xy[:,1,None,None]+delta[None,None,:]
    assert np.all(valid[y,x])
    chips=image[y,x].astype('float32')
    h=np.exp(-.5*(delta/(.49*step))**2)
    window=(h[:,None]*h[None,:])[...,None]
    area=size+5*step+1
    tex=np.zeros((area,area,3),np.float32)
    mass=np.zeros((area,area,1),np.float32)
    q=2*step+1
    for patch,(i,j) in zip(chips,starts,strict=True):
        tex[i:i+q,j:j+q]+=patch*window
        mass[i:i+q,j:j+q]+=window
    cut=np.s_[2*step:2*step+size,2*step:2*step+size]
    assert mass[cut].min()>0.
    tex=tex[cut]/mass[cut]
    assert tex.shape==(size,size,3) and np.isfinite(tex).all() and tex.std()>0
    return tex,dict(centres=len(donor),half_width=step,samples=len(starts),seed=seed)


def support(cam,state):
    """Use nearby observations close to the fitted plate, including coatings and sauce."""
    photo=cam['high'].astype(float)
    mask=cam['target']
    radius=np.sqrt(mask.sum()/np.pi)
    y,x=np.mgrid[:288,:384]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(state['intrinsics']).T
    height=cv2.resize((rays*state['original_depth'][...,None]-cam['origin'])@cam['axes'][:,2]/cam['W'],(640,480))
    low=.25*np.median(height[mask])
    gap=distance_transform_edt(~mask)
    # Do not treat a nearby raised piece as bare support.
    donors=(gap>3)&(gap<.65*radius)&(np.abs(height)<low)
    assert low>0 and donors.sum()>120,(low,donors.sum())
    clean=cam['clean'].astype(float)
    old=cv2.resize(cam['old_visibility'],(640,480)).astype(float)
    exposed=photo*np.exp(cam['shadow_gain']*old[...,None])
    tone=np.median(exposed[donors],axis=0)
    plate=np.median(clean[mask],axis=0)
    chroma=lambda rgb:np.log((rgb+6.)/(np.max(rgb)+6.))
    change=float(np.linalg.norm(chroma(tone)-chroma(plate)))
    # A brightness change alone is not evidence for another material.
    coating=float(smooth((change-.12)/.32))
    y,x=np.nonzero(mask)
    box=np.s_[y.min()-12:y.max()+13,x.min()-12:x.max()+13]
    h,w=mask[box].shape
    # Extrapolate the receiver in the plane, using colour samples on the
    # observed coating, never a colour from inside the selected instance.
    blur=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
    ds=donors.astype(float)
    mass=blur(ds,.34*radius)[box]
    local=(blur(exposed*ds[...,None],.34*radius)[box]+.025*tone)/(mass[...,None]+.025)
    # Texture is an observed high-pass residual with subpixel optical blur.
    detail=exposed-blur(exposed,2.)
    chips,stat=patches(np.clip(detail,-12,12),donors,max(h,w),101)
    boundary=clean[box]
    gain=np.clip(boundary/np.maximum(plate,1.),.72,1.25)
    # At a change of material, the colour must join the visible film, including
    # low-frequency gradients and the contact darkening of the other objects.
    # The old flat plate field remains the low-frequency solution on bare ceramic.
    local_jitter,texture=patches(exposed,donors,max(h,w),193)
    mid=local_jitter[:h,:w].astype(float)
    ripple=mid-blur(mid,.13*radius)
    coating_rgb=local*gain+.47*ripple
    raised=(height>low)&(~mask)
    neighbor_dist=distance_transform_edt(~raised)[box]
    darken=1.-.29*np.exp(-neighbor_dist/(.14*radius))
    fill=(1.-coating)*boundary+coating*coating_rgb*darken[...,None]
    fill+=chips[:h,:w]*(.15+.48*coating)
    edge=1.-smooth((gap-2.)/(.12*radius))
    estimate=clean.copy()
    active=cam['region']
    estimate[active]+=coating*((exposed-clean)*(1.-edge)[...,None])[active]
    feather=edge[box]*active[box]
    estimate[box]+=feather[...,None]*(fill-estimate[box])
    estimate=np.clip(estimate,0.,255.).astype('float32')
    delta=float(abs(estimate[mask]-clean[mask]).mean())
    assert delta>0 and np.isfinite(estimate).all() and not np.any(mask&donors)
    cam.update(clean=estimate,world=cv2.GaussianBlur((estimate/255.)**2.2,(0,0),6.))
    return dict(donors=int(donors.sum()),relative_height=float(low),tone=tone.tolist(),
                plate=plate.tolist(),chroma_distance=change,coating=coating,delta_l1=delta,patches=stat,texture=texture)


def hidden(cam,M,orig,normals,observed,colors):
    # View changes in world space. The material itself follows the rest frame.
    use=~observed
    X=orig[use]
    A=cam['atlas']
    xyz=(X-cam['center'])*A['scale']+A['offset']
    w=(unit(normals[use]@M[:3,:3])**4)
    w/=w.sum(1,keepdims=True)
    assert np.isfinite(w).all() and np.all((xyz>=0)&(xyz<A['size']-1))
    value=np.zeros((len(X),3))
    for i,(j,k) in enumerate([(1,2),(2,0),(0,1)]):
        rgb=np.column_stack([map_coordinates(channel,[xyz[:,k],xyz[:,j]],order=1)
                             for channel in A['texture'][i].transpose(2,0,1)])
        value+=w[:,i,None]*rgb
    # At the observed boundary blend into the true texel over four optical pixels.
    q=X@cam['K'].T
    uv=q[:,:2]/q[:,2:]-.5
    z=map_coordinates(A['depth'],uv[:,::-1].T,order=1,mode='nearest')
    travel=np.maximum(0.,X[:,2]-z)*A['scale']
    a=smooth(travel/4.)
    delta=(value-colors[use])*a[:,None]
    colors[use]+=delta
    A['telemetry']['nonzero']+=int((a>0).sum())
    A['telemetry']['visible_samples']+=len(orig)
    A['telemetry']['absolute_change']+=float(np.abs(delta).sum())
    return colors


def material(cam,P,M,mesh,points,normals,observed):
    return food_radiance(cam,P,M,mesh,points,normals,observed,cam['incoming'],wall=hidden)


def complete_surfaces(cam,state):
    mask=cam['target'];K=cam['K']
    obj=cam['food']
    clean=support(cam,state)
    # The unseen object has no observed UVs. A view-independent tri-planar
    # extension prevents a whole wall sharing a single contour texel.
    front=raster_depth_normal(obj['vertices_source'],obj['faces'][obj['observed_faces']],K,640,480)[0]
    assert np.isfinite(front).sum()>.95*mask.sum()
    near=distance_transform_edt(~np.isfinite(front),return_distances=False,return_indices=True)
    scale=np.sqrt(K[0,0]*K[1,1])/cam['center'][2]
    extent=(obj['vertices_source']-cam['center'])*scale
    offset=4.-extent.min(0)
    size=int(np.ceil(np.ptp(extent,axis=0).max()))+10
    assert 16<size<=768
    valid=distance_transform_edt(mask)>2.5
    surfaces=[patches(cam['high'],valid,size,seed) for seed in [211,307,401]]
    telemetry=dict(nonzero=0,visible_samples=0,absolute_change=0.)
    atlas=dict(size=size,offset=offset,scale=scale,depth=front[tuple(near)],
               texture=[p[0] for p in surfaces],telemetry=telemetry)
    cam.update(atlas=atlas,shade_food=material)
    return dict(source=clean,side=telemetry,side_texture=[p[1] for p in surfaces])
