"""Build a portable, single-piece pickup scene. There is no input trajectory or utensil."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import triangle
from scipy.ndimage import gaussian_filter, map_coordinates, binary_fill_holes, label
from export_pickup_scenes import export
from prepare_projected_pickup import picture,load,save
from foodstateedit.utensils.continuous_entity import contour_pslg, corner_normals, _cap_loss
from foodstateedit.utensils.scene_support import fit_visible_plate
from foodstateedit.conservation.rigid_state import triangle_volume
from foodstateedit.video.contour_render import raster_depth_normal


def volume_mesh(mask,depth,K,plate):
    # Trace the measured boundary on camera rays. The lower cap is the visible
    # support plane. Never use a previously carried object as the volume target.
    shape=triangle.triangulate(contour_pslg(mask,sigma=.28),'pqa4Q')
    uv=np.asarray(shape['vertices'],float)
    tri=np.asarray(shape['triangles'],np.int64)
    p,q,r=uv[tri].transpose(1,0,2)
    assert np.all((q[:,0]-p[:,0])*(r[:,1]-p[:,1])>(q[:,1]-p[:,1])*(r[:,0]-p[:,0]))
    rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T
    sample=lambda image: map_coordinates(gaussian_filter(image.astype(float),.8),[uv[:,1]-.5,uv[:,0]-.5],order=1)
    weight=sample(mask)
    assert weight.min()>.05
    top_z=sample(depth*mask)/weight
    n=plate[:3,2];o=plate[:3,3]
    base_z=(o@n)/(rays@n)
    assert base_z.min()>0 and np.mean(top_z<base_z)>.65,('depth does not support a solid',np.mean(top_z<base_z))
    # A nonnegative thickness constraint, also used at uncertain silhouette pixels.
    top=rays*np.minimum(top_z,base_z-np.median(base_z)*1.e-5)[:,None]
    bottom=rays*base_z[:,None]
    edges=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
    _,ids,count=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    i,j=edges[count[ids]==1].T
    m=len(uv)
    faces=np.vstack([tri[:,[0,2,1]],tri+m,np.c_[i,j,m+j],np.c_[i,m+j,m+i]])
    group=np.arange(len(faces))
    obj=dict(vertices_source=np.vstack([top,bottom]),faces=faces,source_uv=np.vstack([uv,uv]),
        top_source=top,underside_source=bottom,observed_faces=group<len(tri),
        bottom_faces=(group>=len(tri))&(group<2*len(tri)))
    obj['corner_normals_source']=corner_normals(obj)
    edges=np.vstack([faces[:,[j,(j+1)%3]] for j in range(3)])
    assert np.all(np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)[1]==2)
    source=_cap_loss(top,bottom,tri)
    mass=triangle_volume(obj['vertices_source'],faces)
    assert source>0 and abs(mass/source-1)<1.e-8
    for patch in (tri,tri+m):
        d=raster_depth_normal(obj['vertices_source'],patch,K,640,480)[0]
        assert np.array_equal(np.isfinite(d),mask),'unclosed gap between photograph and solid'
    return obj,dict(volume=mass,relative_gap=abs(mass/source-1),active_base_constraint=float((top_z>=base_z).mean()))


def fill_raised_holes(mask,donors,depth,K,plate,W):
    """Only a closed gap that lies above measured support is part of a solid."""
    h,w=depth.shape
    v,u=np.mgrid[:h,:w]
    rays=np.stack([u+.5,v+.5,np.ones_like(u)],axis=2)@np.linalg.inv(K).T
    height=(rays*depth[...,None]-plate[:3,3])@plate[:3,2]/W
    positive=np.median(height[mask])
    assert positive>0 and np.isfinite(height).all()
    floor=max(np.percentile(height[donors],98),.25*positive)
    ids,count=label(binary_fill_holes(mask)&~mask)
    fixed=mask.copy()
    stats=[]
    for k in range(1,count+1):
        hole=ids==k
        q=float(np.quantile(height[hole],.10))
        accept=q>floor and not np.any(donors&hole)
        if accept:
            fixed[hole]=True
        stats.append(dict(pixels=int(hole.sum()),min_q10_W=q,filled=bool(accept)))
    return fixed,dict(min_height_W=float(floor),enclosed=stats,added=int((fixed&~mask).sum()))


def build(src,dest):
    high=picture(src/'photo.png')
    mask=picture(src/'target.png')[...,0]>127
    donors=picture(src/'plate.png')[...,0]>127
    values=load(src/'camera.npz')
    depth,K,span=values['depth'],values['K'],float(values['plate_span_px'])
    assert high.shape==(480,640,3) and depth.shape==donors.shape==mask.shape==(480,640)
    assert K.shape==(3,3) and np.isfinite(K).all() and np.all(np.diag(K)>0)
    assert cv2.connectedComponents(mask.astype('uint8'))[0]==2 and mask.sum()>150
    assert not (donors&mask).any() and donors.sum()>350
    assert np.isfinite(depth).all() and depth.min()>0 and span>0
    W=span*np.median(depth[donors])/K[0,0]
    point,axes,fit=fit_visible_plate(depth,K,donors,mask,mask,np.eye(3),W)
    assert fit['selected_positive_fraction']>.65 and fit['inliers']>=50,fit
    plate=np.eye(4)
    plate[:3,:3]=axes;plate[:3,3]=point
    mask,observations=fill_raised_holes(mask,donors,depth,K,plate,W)
    print('enclosed regions',observations,flush=True)
    obj,info=volume_mesh(mask,depth,K,plate)
    color=cv2.cvtColor(high,cv2.COLOR_RGB2Lab).astype(float)
    diff=np.linalg.norm((color-np.median(color[donors],0))*[.48,1.,1.],axis=-1)
    # The masks have distinct roles. Inference of neighbouring objects never
    # changes the selected object's shape, its colour, or the erasure footprint.
    other=(diff>max(17.,np.percentile(diff[donors],98)+5.))
    resize=lambda x:cv2.resize(x.astype('uint8'),(384,288),interpolation=cv2.INTER_NEAREST_EXACT)>0
    other=resize(other)&~(cv2.dilate(resize(mask).astype('uint8'),np.ones((7,7),'uint8'))>0)
    obstacle=cv2.morphologyEx(other.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
    state=dict(intrinsics=np.diag([.6,.6,1.])@K,T_plate=plate,
               original_depth=cv2.resize(depth,(384,288),interpolation=cv2.INTER_AREA))
    plan=dict(model=obj,W=W,state=state,distance_to_other=cv2.distanceTransform(1-obstacle,cv2.DIST_L2,5))
    export(dest,plan,resize(donors),high,mask)
    save(dest/'reconstruction.json',dict(plate_width=float(W),fit=fit,mesh=info,holes=observations,
         method='Calibrated RGB-D, annotated target and plate evidence. Monocular metric scale not verified.'))


if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    build(args.src,args.dest)
