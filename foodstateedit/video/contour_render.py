"""Coverage-antialiased controls for a single continuous removed entity."""
import numpy as np
import math
from numba import njit
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter,distance_transform_edt
from foodstateedit.utensils.natural_motion import apply
from foodstateedit.utensils.real_scene import utensil_rgb
from foodstateedit.conservation.rigid_state import render_payload
from .scene_space import canonical_mesh,projected_canvas,canvas_field


def area_down(a,width,height):
    if a.ndim==2:
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize((width,height),Image.Resampling.BOX))
    return np.stack([area_down(a[...,k],width,height) for k in range(a.shape[-1])],-1)


@njit(cache=True)
def raster_depth_normal(v,faces,K,width,height,corner_normals=None):
    """Scan-convert only triangle spans; depth/normal buffers, no UV scratch."""
    p=v@K.T;q=p[:,:2]/np.maximum(p[:,2:],1e-12)
    depth=np.full((height,width),np.inf,np.float32);normal=np.zeros((height,width,3),np.float32)
    for fi in range(len(faces)):
        face=faces[fi]
        vv=v[face];t=q[face]
        if (vv[:,2]<=1e-6).any():continue
        y0=max(0,int(math.floor(min(t[0,1],t[1,1],t[2,1]))));y1=min(height-1,int(math.ceil(max(t[0,1],t[1,1],t[2,1]))))
        a,b,c=t[0],t[1],t[2];den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-12:continue
        n=np.cross(vv[1]-vv[0],vv[2]-vv[0]);n/=max(np.sqrt((n*n).sum()),1e-12)
        for iy in range(y0,y1+1):
            sy=iy+.5;left=1e30;right=-1e30
            for edge in range(3):
                u0=t[edge];u1=t[(edge+1)%3];dy=u1[1]-u0[1]
                if abs(dy)>1e-12:
                    f=(sy-u0[1])/dy
                    if -1e-10<=f<=1+1e-10:
                        x=u0[0]+f*(u1[0]-u0[0]);left=min(left,x);right=max(right,x)
                elif abs(sy-u0[1])<1e-10:
                    left=min(left,u0[0],u1[0]);right=max(right,u0[0],u1[0])
            if left>right:continue
            x0=max(0,int(math.ceil(left-.5-1e-8)));x1=min(width-1,int(math.floor(right-.5+1e-8)))
            for ix in range(x0,x1+1):
                sx=ix+.5
                u=((b[1]-c[1])*(sx-c[0])+(c[0]-b[0])*(sy-c[1]))/den
                w=((c[1]-a[1])*(sx-c[0])+(a[0]-c[0])*(sy-c[1]))/den
                if u< -1e-8 or w< -1e-8 or u+w>1+1e-8:continue
                z=1/max(u/vv[0,2]+w/vv[1,2]+(1-u-w)/vv[2,2],1e-12)
                if z<depth[iy,ix]:
                    depth[iy,ix]=z
                    if corner_normals is None:normal[iy,ix]=n
                    else:
                        nn=z*(u/vv[0,2]*corner_normals[fi,0]+w/vv[1,2]*corner_normals[fi,1]+(1-u-w)/vv[2,2]*corner_normals[fi,2])
                        nn/=max(np.sqrt((nn*nn).sum()),1e-12);normal[iy,ix]=nn
    return depth,normal


def _scene(meta,state,payload,ss):
    width,height=meta['size'];K=projected_canvas(meta,state['intrinsics']);Kh=np.diag([ss,ss,1.])@K
    depth=np.asarray(state['original_depth'],np.float32)
    valid=np.isfinite(depth)&(depth>0)
    near=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    depth=np.where(valid,depth,depth[tuple(near)])
    A=projected_canvas(meta,np.eye(3));inv=np.linalg.inv(np.diag([ss,ss,1.])@A)
    yy,xx=np.mgrid[:height*ss,:width*ss]
    sx=inv[0,0]*(xx+.5)+inv[0,2]-.5;sy=inv[1,1]*(yy+.5)+inv[1,2]-.5
    scene=map_coordinates(depth,[sy,sx],order=1,mode='nearest')
    floor,_=raster_depth_normal(payload['vertices_source'],payload['faces'][payload['bottom_faces']],Kh,width*ss,height*ss)
    scene[np.isfinite(floor)]=floor[np.isfinite(floor)]
    return K,Kh,scene


def _background(scene,Kh,ss,width,height):
    z=np.asarray(scene,np.float32)
    dy,dx=np.gradient(gaussian_filter(z,1.2*ss))
    normal=np.stack([-dx*Kh[0,0],-dy*Kh[1,1],z],-1)
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-8)
    light=np.array([-.35,-.45,.82]);light/=np.linalg.norm(light)
    shade=198*(.55+.45*np.maximum(normal@light,0))
    return area_down(shade,width,height)


def clay_frames(meta,payload,tool,old,state,tr,info,supersampling=2,indices=None,layers=False):
    """Render at twice the FINAL control size, then filter premultiplied coverage."""
    w,h=meta['size'];ss=supersampling;W=info.get('action_scale',info['plate_width'])
    _,Kh,scene=_scene(meta,state,payload,ss)
    background=_background(scene,Kh,ss,w,h)
    light=np.array([-.35,-.45,.82]);light/=np.linalg.norm(light)
    for f in (range(len(tr['poses_camera'])) if indices is None else indices):
        mesh=canonical_mesh(meta['utensil'],tool,old,tr,W,f)
        tz,tn=raster_depth_normal(apply(tr['poses_camera'][f],mesh['vertices']),mesh['faces'],Kh,w*ss,h*ss)
        pose=tr['material_poses_camera'][f]
        normals=payload['corner_normals_source']@pose[:3,:3].T
        fz,fn=raster_depth_normal(apply(pose,payload['vertices_source']),payload['faces'],Kh,w*ss,h*ss,normals)
        food=np.isfinite(fz)&(fz<=tz)&(fz<=scene+.001*W)
        utensil=np.isfinite(tz)&~food&(tz<=scene+.001*W)
        if f==0:utensil[:]=False
        shade=np.zeros(scene.shape,np.float32)
        for visible,normals,gain in [(food,fn,1.),(utensil,tn,.88)]:
            n=normals[visible];n*=np.where(n[:,2:3]<0,-1.,1.)
            shade[visible]=gain*198*(.55+.45*np.maximum(n@light,0))
        coverage=area_down((food|utensil).astype(np.float32),w,h)
        grey=area_down(shade,w,h)+background*(1-coverage)
        rgb=np.repeat(np.uint8(np.clip(grey,0,255))[...,None],3,-1)
        if layers:
            # Coverage is filtered, not thresholded then enlarged. A backend
            # decides how to encode it on its own latent/temporal grid.
            yield f,dict(control=rgb,food=area_down(food.astype(np.float32),w,h),
                         tool=area_down(utensil.astype(np.float32),w,h))
        else:yield f,rgb


def endpoint(meta,payload,tool,old,state,tr,info,source,after,dst,supersampling=2):
    w,h=meta['size'];ss=supersampling;W=info.get('action_scale',info['plate_width'])
    _,Kh,scene=_scene(meta,state,payload,ss)
    mesh=canonical_mesh(meta['utensil'],tool,old,tr,W,-1)
    urgb,uz=utensil_rgb(mesh,tr['poses_camera'][-1],meta['utensil'],source,Kh,w*ss,h*ss,environment_intrinsics=state['intrinsics'])
    food=dict(payload,transform=tr['material_poses_camera'][-1])
    frgb,fz,observed=render_payload(food,source,Kh,w*ss,h*ss)
    fm=np.isfinite(fz)&(fz<=uz)&(fz<=scene+.001*W)
    tm=np.isfinite(uz)&~fm&(uz<=scene+.001*W)
    color=np.zeros((h*ss,w*ss,3),np.float32);color[fm]=frgb[fm];color[tm]=urgb[tm]
    coverage=area_down((fm|tm).astype(np.float32),w,h)
    background=canvas_field(after,meta).astype(float)
    image=np.uint8(np.clip(area_down(color,w,h)+background*(1-coverage[...,None]),0,255))
    Image.fromarray(image).save(dst/'last_reference.png')
    maps={'tool':tm,'food':fm,'observed':fm&observed,'inferred':fm&~observed}
    for name,m in maps.items():Image.fromarray(np.uint8(np.clip(area_down(m.astype(np.float32),w,h)*255,0,255))).save(dst/(name+'_mask.png'))
    return image
