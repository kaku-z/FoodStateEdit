"""A camera-space light field for reflective utensils. No input from the decoder."""
import numpy as np
import cv2
from scipy.ndimage import map_coordinates
from scipy.special import ndtri
from .native_pickup import apply, unit, local_normals, smooth, food_rgb
from .pickup_receiver import plate_log_shadow


def edge_scale(image,mask):
    """Estimate an effective Gaussian PSF from cross-edge profiles in the input."""
    signed=cv2.distanceTransform(mask.astype('uint8'),2,5)-cv2.distanceTransform((~mask).astype('uint8'),2,5)
    y,x=np.nonzero(signed==1.)
    gy,gx=np.gradient(cv2.GaussianBlur(signed,(0,0),2.4))
    direction=unit(np.column_stack([gy[y,x],gx[y,x]]))
    s=np.arange(-6.,6.01,.25)
    q=np.stack([y,x],1)[:,:,None]+direction[:,:,None]*(s-.5)
    Y=image@np.array([.299,.587,.114])
    intensity=map_coordinates(Y,q.transpose(1,0,2),order=1)
    a=intensity[:,:7].mean(1)
    b=intensity[:,-7:].mean(1)
    good=(a-b>36)&(intensity[:,:7].std(1)<9)&(intensity[:,-7:].std(1)<12)
    p=(intensity[good]-a[good,None])/(b[good,None]-a[good,None])
    q=np.abs(p[:,:,None]-np.array([.16,.5,.84])).argmin(1)
    valid=(q[:,0]<q[:,1])&(q[:,1]<q[:,2])&(np.abs(s[q[:,1]])<=1.5)
    sigma=(s[q[valid,2]]-s[q[valid,0]])/(2*ndtri(.84))
    assert len(sigma)>=9 and np.isfinite(sigma).all()
    return float(np.median(sigma)),len(sigma)


def environment(cam,points,R):
    """Trace rays to the visible photograph or to soft overhead emitters outside its field."""
    U=cam['axes']
    pos=(points-cam['origin'])@U/cam['W']
    a,b,c=(R@U).T
    # Oblique reflection from dark walls, warm work surfaces and the upper room.
    angle=np.arctan2(a,b)
    floor=.07+.19*(.5+.5*np.sin(3*angle+.2))+.065*np.cos(7*angle)
    room=np.maximum(.035,floor)[:,None]*np.array([1.05,.99,.91])
    top=.43+.12*a-.15*b
    room+=smooth((c-.10)/.53)[:,None]*(top[:,None]*np.array([.97,1.,1.04])-room)
    # Finite panels subtend a different solid angle at every point of the metal.
    z=(2.85-pos[:,2])/np.maximum(c,.12)
    x=pos[:,0]+z*a
    y=pos[:,1]+z*b
    u=.95*x+.31*y
    v=-.31*x+.95*y
    def light(x,y,w,h,s):
        return smooth((w+s-abs(x))/(2*s))*smooth((h+s-abs(y))/(2*s))
    panel=light(u+1.25,v+.85,.71,1.23,.21)+.63*light(u-1.83,v+.71,.26,1.35,.26)
    room+=panel[:,None]*np.array([1.7,1.8,1.95])
    room*=1-.70*light(u-.03,v-.06,.43,.35,.24)[:,None]
    side=smooth((-b-.46)/.43)*np.exp(-((c-.32)/.23)**2)
    room+=side[:,None]*np.array([.88,.83,.72])
    # High side window. The darker casements form narrow lines on curved steel.
    lon=np.arctan2(-a,b)
    lon=lon+.16*c-.095*pos[:,0]
    window=light(lon-.82,c-.29,.43,.54,.17)
    frame=light(lon-.85,c-.28,.081,.57,.118)
    lintel=light(lon-.82,c-.22,.43,.066,.120)
    room+=(window*(.89+.25*b-.34*a*a))[:,None]*np.array([.84,.87,.92])
    room*=1-.80*np.maximum(frame,lintel)[:,None]
    toward=c<-.04
    if np.any(toward):
        d=-pos[toward,2]/c[toward]
        q=points[toward]+R[toward]*(d*cam['W'])[:,None]
        screen=q@cam['K'].T
        assert np.isfinite(screen).all()
        uv=screen[:,:2]/screen[:,2,None]-.5
        x,y=uv.T
        weight=smooth(np.min([x,y,639-x,479-y],axis=0)/30.)*smooth(d/.02)
        reflected=np.column_stack([map_coordinates(cam['world'][...,j],[y,x],order=1) for j in range(3)])
        room[toward]+=weight[:,None]*(.022+.86*reflected-room[toward])
    return room


def surface(cam,P,M,points,normals):
    kind=cam['kind']
    q=(points-P[:3,3])@P[:3,:3]/cam['W']
    V=unit(-points)
    basis=np.linalg.inv(M[:3,:3]).T@cam['basis']
    rel=(points-apply(M,cam['center']))@basis/cam['radius']
    dist=np.linalg.norm(rel,axis=1)
    near=np.exp(-np.maximum(0.,dist-.85)/.27)
    if kind=='chopsticks':
        # Grain and gloss belong to the wooden shaft; lighting is fixed in space.
        x,y,z=q.T
        t=np.clip(-x/.9,0,1)
        side=np.sign(y)
        grain=940*(z-.02*t*(side>0))+2*np.sin(6*x)+18*x+side
        diffuse=.45+.52*np.maximum(0,normals@unit(np.array([-.46,-.36,-1.])))
        diffuse*=.92+.046*np.sin(grain)+.032*np.sin(2.14*grain+1.8)+.018*np.sin(68*x+23*y)
        reflect=.048*np.maximum(0,(normals*unit(V+np.array([-.51,-.54,-.77]))).sum(1))**15
        return cam['exposure']*(diffuse[:,None]*np.array([.33,.213,.104])+reflect[:,None])*(1-.28*near[:,None])
    assert kind in ('fork','spoon')
    N=normals@P[:3,:3]
    if cam['tool_normals'] is None:
        N=local_normals(kind,q,N)
    if kind=='fork' and cam['tool_normals'] is None:
        # Continuous convex shoulder behind the tines, soft rolled steel near the rim.
        x,y,_=q.T
        thick=smooth((-x-.092)/.056)*smooth((x+.25)/.054)
        N[:,0]+=.11*thick*np.sin(35*(x+.144))
        N[:,1]+=.13*thick*np.sin(45*y)
    N=unit(N)@P[:3,:3].T
    dot=np.sum(N*V,axis=1)
    R=2*N*dot[:,None]-V
    L=environment(cam,points,R)
    ray=R@basis/cam['radius']
    t=np.maximum(0.,-np.sum(ray*rel,axis=1)/np.sum(ray*ray,axis=1))
    miss=np.linalg.norm(rel+t[:,None]*ray,axis=1)
    coverage=smooth((1.22-miss)/.44)*smooth(t/(.016*cam['W']))
    L+=.82*coverage[:,None]*(cam['photo_color']-L)
    fresnel=.78+.20*(1-abs(dot))**5
    L=(.024+L*fresnel[:,None])*(1-.29*near[:,None])
    return 1-np.exp(-1.22*L*cam['exposure'])


def chromatic_scale(image,mask):
    """Fit the sensor edge along the measured RGB contrast, in either direction."""
    signed=cv2.distanceTransform(mask.astype('uint8'),2,5)-cv2.distanceTransform((~mask).astype('uint8'),2,5)
    y,x=np.nonzero(signed==1.)
    gy,gx=np.gradient(cv2.GaussianBlur(signed,(0,0),2.4))
    direction=unit(np.column_stack([gy[y,x],gx[y,x]]))
    s=np.arange(-6.,6.01,.25)
    q=np.stack([y,x],1)[:,:,None]+direction[:,:,None]*(s-.5)
    samples=np.stack([map_coordinates(v.astype(float),q.transpose(1,0,2),order=1)
                      for v in image.transpose(2,0,1)],axis=-1)
    a=samples[:,:7].mean(1)
    b=samples[:,-7:].mean(1)
    d=b-a
    strength=np.linalg.norm(d,axis=1)
    edge=strength>36.
    assert edge.any()
    p=np.einsum('ntc,nc->nt',samples[edge]-a[edge,None],d[edge])/strength[edge,None]**2
    uniform=(p[:,:7].std(1)<.13)&(p[:,-7:].std(1)<.13)
    crossings=np.abs(p[:,:,None]-np.array([.16,.5,.84])).argmin(1)
    valid=uniform&(crossings[:,0]<crossings[:,1])&(crossings[:,1]<crossings[:,2])&(np.abs(s[crossings[:,1]])<=1.5)
    sigma=(s[crossings[valid,2]]-s[crossings[valid,0]])/(2*ndtri(.84))
    print('RGB contrast profiles',int(edge.sum()),'edge-localized',len(sigma),flush=True)
    assert len(sigma)>=9 and np.isfinite(sigma).all(),len(sigma)
    return float(np.median(sigma)),len(sigma)


def calibrate(cam,donors,*,profile=edge_scale):
    photo=cam['high']
    mask=cam['target']
    sigma,n=profile(photo,mask)
    # Part of the measured edge width comes from gradual material variation.
    assert .3<sigma<3,(sigma,n)
    clean,area,fit=plate_log_shadow(photo,mask,donors,rgb=profile is chromatic_scale)
    world=cv2.GaussianBlur(((clean/255)**2.2).astype(np.float32),(0,0),6.)
    cam.update(clean=clean,region=area,world=world,shade_tool=surface,psf=float(np.sqrt(.42**2+(.42*sigma)**2)))
    return dict(receiver=fit,observed_blur=sigma,profiles=n,psf_px=cam['psf'])
