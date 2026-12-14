"""Lighting for controls only. The carried solid is its own reflection and shadow caster."""
import numpy as np
import cv2
from numba import njit
from scipy.ndimage import map_coordinates
from .photo_transport import source_light
from .pickup_environment import environment,unit,apply,smooth
from .native_pickup import project,food_radiance
from .pickup_illumination import shadow_fraction


def ray_tree(food):
    # A preorder bounding volume hierarchy. Offsets point to the next node
    # after this subtree, so traversal requires no fixed-size stack.
    tris=food['vertices_source'][food['faces']].astype(float)
    centroids=tris.mean(1)
    box=[];links=[];order=[]
    def split(idx):
        x=tris[idx].reshape(-1,3)
        j=len(box)
        box.append([x.min(0),x.max(0)])
        start=len(order)
        links.append([start,0,0])
        if len(idx)<=8:
            order.extend(idx)
            links[j][1]=len(order)
        else:
            dim=np.ptp(centroids[idx],axis=0).argmax()
            n=len(idx)//2
            ids=idx[np.argpartition(centroids[idx,dim],n)]
            split(ids[:n])
            split(ids[n:])
        links[j][2]=len(box)
    split(np.arange(len(tris)))
    assert np.array_equal(np.sort(order),np.arange(len(tris)))
    triangles=tris[order].copy()
    triangles[:,1:]-=triangles[:,:1]
    return (np.array(box),np.array(links,dtype=np.int64),triangles)


@njit(cache=True)
def cast_first(points,rays,box,links,tris,epsilon):
    depth=np.full(len(points),np.inf)
    for i in range(len(points)):
        sx,sy,sz=points[i]
        x,y,z=rays[i]
        j=0
        while j<len(box):
            start,end,jump=links[j]
            lo,hi=epsilon,depth[i]
            for d in range(3):
                v=rays[i,d]
                a=box[j,0,d]-points[i,d]
                b=box[j,1,d]-points[i,d]
                if abs(v)<1.e-12:
                    if a>0. or b<0.:
                        hi=-1.
                else:
                    l=a/v
                    h=b/v
                    lo=max(lo,min(l,h))
                    hi=min(hi,max(l,h))
            if hi<lo:
                j=jump
                continue
            for h in range(start,end):
                x0,y0,z0=tris[h,0]
                a,b,c=tris[h,1]
                u,v,w=tris[h,2]
                ix,iy,iz=y*w-z*v,z*u-x*w,x*v-y*u
                det=a*ix+b*iy+c*iz
                if abs(det)<1.e-16:
                    continue
                X,Y,Z=sx-x0,sy-y0,sz-z0
                f=(X*ix+Y*iy+Z*iz)/det
                if 0.<=f<=1.:
                    hx,hy,hz=Y*c-Z*b,Z*a-X*c,X*b-Y*a
                    g=(x*hx+y*hy+z*hz)/det
                    distance=(u*hx+v*hy+w*hz)/det
                    if 0.<=g<=1.-f and epsilon<distance<depth[i]:
                        depth[i]=distance
            j+=1
    return depth


def on_load(cam,P,M,mesh,points,normals,observed):
    return food_radiance(cam,P,M,mesh,points,normals,observed,cam['incoming'])


def perimeter(cam,points,R):
    # Directions outside the photograph need a prior. A cylindrical room with
    # a shaded worktop and interrupted window strips spans all azimuths.
    L=environment(cam,points,R)
    x,y,z=((points-cam['origin'])@cam['axes']/cam['W']).T
    u,v,w=(R@cam['axes']).T
    side=(w>-.22)&(w<.63)
    if np.any(side):
        a=u[side]**2+v[side]**2
        b=x[side]*u[side]+y[side]*v[side]
        c=x[side]**2+y[side]**2-3.2**2
        assert (c<0).all() and (a>0).all()
        t=(np.sqrt(b*b-a*c)-b)/a
        angle=np.arctan2(y[side]+t*v[side],x[side]+t*u[side])
        h=z[side]+t*w[side]
        strength=smooth((w[side]+.22)/.20)*smooth((.63-w[side])/.27)
        sky=.10+.52*np.maximum(0.,np.cos(angle-cam['window_angle']))
        frame=smooth((.95-np.cos(10*angle))/.65)
        panel=smooth((h-.28)/.26)*smooth((1.85-h)/.31)
        rail=smooth((np.abs(h-.97)-.03)/.18)
        wall=.032+.16*smooth((h-.03)/.23)+sky*panel*frame*rail*1.75
        wall+=.18*np.exp(-((h+.13)/.08)**2)
        L[side]+=strength[:,None]*(wall[:,None]*np.array([.98,1.,1.02])-L[side])
    return L


def reflection(cam,M,points,R,incident=perimeter):
    inv=np.linalg.inv(M[:3,:3]).T
    local=(points-M[:3,3])@inv
    rays=R@inv
    d=cast_first(local,rays,*cam['ray_tree'],cam['W']*.0001)
    live=np.isfinite(d)
    L=incident(cam,points,R)
    # A miss sees the scene lighting. A hit sees the texture on the same
    # surface used for the load. Back and side colours remain estimates.
    if np.any(live):
        hit=local[live]+d[live,None]*rays[live]
        u,v=project(hit,cam['K']).T-.5
        assert np.all((0<u)&(u<639)&(0<v)&(v<479))
        sample=np.column_stack([map_coordinates(c,[v,u],order=1) for c in cam['diffuse_map']])
        # Split between microfacet reflection and the broader lobe of brushed steel.
        L[live]+=.66*(sample*.81-L[live])
    stats=cam['radiance_log']
    stats['metal_rays']+=len(live)
    stats['food_intersections']+=int(live.sum())
    return L


def surface(cam,P,M,points,normals):
    V=unit(-points)
    incidence=(V*normals).sum(1)
    kind=cam['kind']
    stats=cam['radiance_log']
    stats['samples']+=len(points)
    if kind=='chopsticks':
        # The plate-side stick sees the shadow of the same broccoli surface
        # that deforms under the two contacts.
        x,y,z=((points-P[:3,3])@P[:3,:3]/cam['W']).T
        slope=z-.02*np.clip(-x/.9,0.,1.)*(y>0)
        grain=910*slope+2*np.sin(6*x)+18*x+np.sign(y)
        c=cam['incoming']
        value=(.52+.46*np.maximum(0.,normals@c))
        value*=.95+.028*np.sin(grain)+.019*np.sin(2.14*grain+1.8)+.014*np.sin(68*x+23*y)
        shine=.044*np.maximum(0.,(normals*unit(V+c)).sum(1))**17
        mat=value[:,None]*np.array([.35,.24,.135])+shine[:,None]
        food=cam['food'];faces=food['faces']
        receiver=(points-cam['origin'])@cam['axes']/cam['W']
        cloud=(apply(M,food['vertices_source'])-cam['origin'])@cam['axes']/cam['W']
        shade=shadow_fraction(receiver[None],cloud,faces,cloud,faces[:0],cam['lights'][::4])[0]
        stats['shaded_samples']+=int((shade>.05).sum())
        return cam['exposure']*mat*np.exp(-cam['shadow_gain']*2.2*shade[:,None])
    assert kind in ('fork','spoon')
    R=2.*incidence[:,None]*normals-V
    axis=P[:3,0]
    tangent=unit(np.cross(R,axis))
    across=np.cross(tangent,R)
    # Fixed quadrature in the moving local frame prevents sampling flicker.
    light=.4*reflection(cam,M,points,R)
    for offset in (tangent*.070,across*.038):
        for s in (-1,1):
            light+=.15*reflection(cam,M,points,unit(R+s*offset))
    fresnel=.76+.22*(1.-np.abs(incidence))**5
    return 1.-np.exp(-cam['exposure']*1.26*(.016+light*fresnel[:,None]))


def photo_weight(cam,mesh,P,M,labels,rgb):
    # Turn off the resting image observation as the real projected surface
    # moves away from its initial photosites. Never modify a decoded video.
    f=cam['food']['vertices_source']
    distance=np.linalg.norm(project(apply(M,f),cam['K'])-project(f,cam['K']),axis=1)
    weight=1.-smooth(distance.mean()/(1.5*cam['psf']))
    if weight>0:
        away=cv2.distanceTransform((labels!=2).astype('uint8'),2,5)
        alpha=weight*smooth((away-1.5)/3.)*(cam['target']&(labels==1))
        x,y=project(f,cam['K']).T
        y0,y1=int(y.min())-3,int(y.max())+4
        x0,x1=int(x.min())-3,int(x.max())+4
        assert x0>=0 and y0>=0 and x1<=640 and y1<=480
        area=np.s_[y0:y1,x0:x1]
        a=alpha[area][...,None]
        rgb[area]=np.rint(rgb[area]*(1-a)+cam['high'][area]*a).astype('uint8')
    return rgb


def gaussian_directions():
    i=np.arange(99,dtype=float)
    r=np.sqrt(-2.*np.log(1.-(i+.5)/len(i)))
    t=i*np.pi*(3.-np.sqrt(5.))
    return np.c_[np.cos(t)*r,np.sin(t)*r]


def illumination(cam,*,rgb=False):
    info=source_light(cam,emitters=gaussian_directions,rgb=rgb)
    light=unit(cam['axes']@np.r_[info['incoming_mean'],1.])
    assert abs(light@light-1)<1.e-8
    stats=dict(samples=0,metal_rays=0,food_intersections=0,shaded_samples=0)
    tex=cv2.GaussianBlur((cam['texture']/255.)**2.2,(0,0),1.3)
    cam.update(incoming=light,window_angle=float(np.arctan2(*info['incoming_mean'][::-1])),
               ray_tree=ray_tree(cam['food']),diffuse_map=tex.transpose(2,0,1),
               radiance_log=stats,shade_tool=surface,shade_food=on_load,rest=photo_weight)
    return dict(info,radiance=stats,emitters=len(cam['lights']))
