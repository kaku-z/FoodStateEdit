"""Camera integration before video synthesis. Work in camera coordinates and plate widths."""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from .contour_render import raster_depth_normal
from ..utensils.natural_motion import apply
from ..utensils.contact_actions import smooth
from ..utensils.geometry import ForkSpec, SpoonSpec, ChopsticksSpec


def unit(v):
    lengths=np.linalg.norm(v,axis=-1,keepdims=True)
    assert (lengths>1e-12).all()
    return v/lengths


def local_normals(kind,q,n):
    """Shading normals of rounded sections in local tool coordinates."""
    x,y,z=q.T
    if kind=='chopsticks':
        return n
    if kind=='fork':
        fork=ForkSpec()
        tine=x>=-fork.tine_length
        head=(~tine)&(x>=-fork.tine_length-fork.head_length)
        span=np.linspace(-fork.tine_span/2,fork.tine_span/2,fork.tines)
        dy=y[:,None]-span
        centre=span[np.argmin(abs(dy),axis=1)]
        taper=np.clip(1+x/fork.tine_length,0,1)
        width=fork.tine_half_width*(1-.55*taper**3)
        ty=(y-centre)/width
        s=np.clip((-x-fork.tine_length)/fork.head_length,0,1)
        hy=y/(.5*fork.head_width*(1-.55*s**1.5))
        sy=y/(.012+.01*np.clip((-x-.19)/.56,0,1))
        across=np.clip(np.where(tine,ty,np.where(head,hy,sy)),-1,1)
        c=np.where(tine,.48,np.where(head,.24,.38))
        nx=np.where(tine,.18*taper-.085,np.where(head,.26*s-.12,
                    .21*smooth((-x-.22)/.09)+.064*np.cos(14*x)))
        ny=c*across+1.18*across**9
        rounded=unit(np.stack([nx,ny,np.ones_like(nx)],axis=1))
        return np.where((abs(n[:,2])>.60)[:,None],rounded,n)
    assert kind=='spoon'
    spoon=SpoonSpec()
    bowl=x>=-.114
    shape=1-(x/spoon.bowl_a)**2-(y/spoon.bowl_b)**2
    bowl_n=unit(np.column_stack([-spoon.bowl_c*x/spoon.bowl_a**2,
        -spoon.bowl_c*y/spoon.bowl_b**2,np.sqrt(np.clip(shape,.002,1))]))
    t=np.clip((-x-.1104)/.576,0,1)
    hw=.022*.816*(1-.45*np.sin(np.pi*np.clip(t*1.6,0,1))+.5*t**2)/1.2
    u=np.clip(y/hw,-1,1)
    handle_n=unit(np.column_stack([.106*np.sqrt(t)+.03*np.cos(20*x),.43*u+.94*u**9,np.ones_like(x)]))
    return np.where(bowl[:,None],bowl_n,np.where((abs(n[:,2])>.6)[:,None],handle_n,n))


def response(kind,pose,points,normals,K,W,environment):
    rotation=pose[:3,:3]
    q=(points-pose[:3,3])@rotation/W
    camera=unit(-points)
    N=local_normals(kind,q,normals@rotation)@rotation.T
    N=np.where(((camera*N).sum(1)<0)[:,None],-N,N)
    if kind=='chopsticks':
        # Grain phase is tied to the stick, never to the image plane.
        x,y,z=q.T
        s=np.clip(-x/ChopsticksSpec().length,0,1)
        side=np.sign(y)
        phase=1200*(z-s*.02*(side>0))+3*np.sin(6*x)+21*x+1.8*side
        grain=.94+.043*np.sin(phase)+.018*np.sin(2.3*phase)+.026*np.sin(103*x)
        light=unit(np.array([-.45,-.55,-1.]))
        diffuse=.42+.58*np.maximum(N@light,0.)
        spec=.11*np.maximum((N*unit(camera+light)).sum(1),0.)**24
        return (grain*diffuse)[:,None]*np.array([.59,.33,.14])+spec[:,None]
    # Sample a fixed room along the changing reflection vector. Dark trim and
    # extended luminous panels give smooth highlights on the curved sections.
    nv=(N*camera).sum(1,keepdims=True)
    R=2*N*nv-camera
    a,b,c=R.T
    lon=np.arctan2(a,-c); lat=np.arcsin(np.clip(b,-1,1))
    h,w=environment.shape[:2]
    grid=[(lat/np.pi+.5)*(h-1),(lon/(2*np.pi)+.5)*(w-1)]
    sample=np.column_stack([map_coordinates(environment[...,j],grid,order=1) for j in range(3)])
    warm=sample*.38+sample.mean(1,keepdims=True)*.62
    ceiling=.13+.17*(1-c[:,None])*.5+.22*warm
    reflected=.038+.57*warm
    frac=smooth((c-.12)/.69)
    radiance=(1-frac[:,None])*ceiling+frac[:,None]*reflected
    strip=.064+.48*a+.88*b-.22*c
    trim=np.exp(-((strip+.36)/.135)**2)+.75*np.exp(-((a+.16*c-.52)/.11)**2)
    radiance*=1.-.84*np.clip(trim[:,None],0.,1.)
    panel=1.63*np.exp(-((strip-.09)/.115)**2)+.87*np.exp(-((strip+.61)/.097)**2)
    panel+=.75*np.exp(-((a+.16*c-.29)/.085)**2)+.34*np.exp(-((a-.85)/.27)**2)
    radiance+=panel[:,None]*np.array([.99,1.0,1.03])
    radiance*=.83+.17*(1-nv)**5
    # Shoulder for the finite exposure of the source camera.
    return 1.-np.exp(-radiance)


def paint_tool(mesh,pose,kind,W,K,oversample,depth,env):
    h,w=depth.shape
    Kh=np.diag([oversample,oversample,1.])@K
    z,n=raster_depth_normal(apply(pose,mesh['vertices']),mesh['faces'],Kh,w,h)
    mask=np.isfinite(z)&(z<=depth+.0001*W)
    y,x=np.nonzero(mask)
    pts=np.column_stack([x+.5,y+.5,np.ones(len(y))])@np.linalg.inv(Kh).T*z[mask,None]
    rad=response(kind,pose,pts,n[mask],K,W,env)
    assert rad.shape==(len(y),3) and np.isfinite(rad).all()
    return mask,rad


def integrate(under,mesh,pose,kind,W,K,depth,env,ss=3):
    # Average premultiplied radiance before display encoding. The background
    # already has the camera PSF, so filter the foreground residual only.
    h,w=under.shape[:2]
    zbuf=cv2.resize(depth,(ss*w,ss*h),interpolation=cv2.INTER_NEAREST)
    m,rad=paint_tool(mesh,pose,kind,W,K,ss,zbuf,env)
    foreground=np.zeros((h*ss,w*ss,3),np.float32)
    exposure=np.percentile(env.mean(2),80)/(.79**2.2)
    foreground[m]=rad*exposure
    alpha=cv2.resize(m.astype('float32'),(w,h),interpolation=cv2.INTER_AREA)
    rgb=cv2.resize(foreground,(w,h),interpolation=cv2.INTER_AREA)
    alpha=cv2.GaussianBlur(alpha,(0,0),.62)
    rgb=cv2.GaussianBlur(rgb,(0,0),.62)
    output=rgb+(1-alpha[...,None])*(under.astype('float32')/255)**2.2
    return np.rint(255*np.clip(output,0.,1.)**(1/2.2)).astype('uint8'),alpha
