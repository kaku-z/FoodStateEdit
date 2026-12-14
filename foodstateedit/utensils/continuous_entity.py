"""A subpixel photographic contour, one closed solid, and its source depth loss.

The hidden wall is a camera-ray frustum, not a measured food reconstruction.
Unlike a union of square cells, its source silhouette follows a continuous
contour. Source exposure and every carried pose use these same triangles.
"""
import hashlib
import numpy as np
from scipy.ndimage import (distance_transform_edt, gaussian_filter,
                           map_coordinates, binary_fill_holes, label)
from skimage.measure import find_contours, approximate_polygon
from foodstateedit.conservation.rigid_state import triangle_volume


def contour_pslg(mask, sigma=.8, subpixels=4, tolerance=.12):
    """Smooth a signed distance, then trace subpixel polygon segments/holes."""
    m=np.pad(np.asarray(mask,bool),3)
    field=gaussian_filter(distance_transform_edt(m)-distance_transform_edt(~m),sigma)
    yy,xx=np.nonzero(m);y0,y1=yy.min()-2,yy.max()+2;x0,x1=xx.min()-2,xx.max()+2
    y=np.arange(y0,y1+1/subpixels,1/subpixels);x=np.arange(x0,x1+1/subpixels,1/subpixels)
    Y,X=np.meshgrid(y,x,indexing='ij')
    fine=map_coordinates(field,[Y,X],order=3,mode='constant',cval=-4.)
    vertices=[];segments=[];offset=0
    for curve in find_contours(fine,0.):
        curve=curve/subpixels+np.array([y0,x0])-3
        curve=approximate_polygon(curve,tolerance=tolerance)
        if np.linalg.norm(curve[0]-curve[-1])<1e-7:curve=curve[:-1]
        if len(curve)<3:continue
        uv=curve[:,::-1]+.5
        vertices.extend(uv)
        segments.extend(np.c_[np.arange(len(uv))+offset,np.roll(np.arange(len(uv)),-1)+offset])
        offset+=len(uv)
    positive=fine>0
    holes=[];regions,n=label(binary_fill_holes(positive)&~positive)
    for k in range(1,n+1):
        d=distance_transform_edt(regions==k);i,j=np.unravel_index(d.argmax(),d.shape)
        holes.append([j/subpixels+x0-3+.5,i/subpixels+y0-3+.5])
    out=dict(vertices=np.asarray(vertices,float),segments=np.asarray(segments,np.int32))
    if holes:out['holes']=np.asarray(holes,float)
    return out


def _cap_loss(top,bottom,triangles):
    """Exact difference of the two camera depth surfaces (side rays add zero)."""
    def signed(v):
        a,b,c=(v[triangles[:,k]] for k in range(3))
        return np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6.
    return float(signed(bottom)-signed(top))


def corner_normals(payload):
    """Smooth within photographed top / hidden wall / bottom, retaining their creases."""
    v=payload['vertices_source'];f=payload['faces']
    face_normals=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    result=np.zeros((len(f),3,3),float)
    for group in [payload['observed_faces'],payload['bottom_faces'],~(payload['observed_faces']|payload['bottom_faces'])]:
        acc=np.zeros_like(v)
        for k in range(3):np.add.at(acc,f[group,k],face_normals[group])
        acc/=np.maximum(np.linalg.norm(acc,axis=-1,keepdims=True),1e-12)
        result[group]=acc[f[group]]
    return result


def build_continuous_entity(source,photo_mask,old_payload,state,carry_pose,*,volume_from_depth=False,
                            contour_sigma=.8):
    import triangle
    pslg=contour_pslg(photo_mask,sigma=contour_sigma)
    mesh=triangle.triangulate(pslg,'pqa4Q')
    uv=np.asarray(mesh['vertices'],float);tri=np.asarray(mesh['triangles'],np.int64)
    a,b,c=(uv[tri[:,k]] for k in range(3))
    signed=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    tri[signed<0]=tri[signed<0][:,[0,2,1]]
    rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(state['intrinsics']).T
    depth=state['original_depth'];valid=photo_mask&np.isfinite(depth)&(depth>0)
    weight=gaussian_filter(valid.astype(float),.8)
    smooth=gaussian_filter(np.where(valid,depth,0.),.8)/np.maximum(weight,1e-12)
    nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    smooth=np.where(weight>1e-5,smooth,smooth[tuple(nearest)])
    top_z=map_coordinates(smooth,[uv[:,1]-.5,uv[:,0]-.5],order=1,mode='nearest')
    plate=state['T_plate'];normal=plate[:3,2];point=plate[:3,3]
    old_local=(old_payload['underside_source']-point)@plate[:3,:3]
    bottom_height=float(np.median(old_local[:,2]))
    bottom_z=(point@normal+bottom_height)/(rays@normal)
    top_z=np.minimum(top_z,bottom_z-np.median(bottom_z)*1e-5)
    bottom=rays*bottom_z[:,None]
    original_top=rays*top_z[:,None]
    n=len(uv)
    edges=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
    _,inv,counts=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    boundary=edges[counts[inv]==1]
    sides=np.vstack([np.c_[boundary[:,0],boundary[:,1],n+boundary[:,1]],
                     np.c_[boundary[:,0],n+boundary[:,1],n+boundary[:,0]]])
    faces=np.vstack([tri[:,[0,2,1]],n+tri,sides])
    previous_volume=triangle_volume(old_payload['vertices_source'],old_payload['faces'])
    # A newly selected whole instance has a different amount from a previously
    # selected fragment. Its target is the integral between its inferred top
    # and bottom surfaces, rather than squeezing it into the old bite volume.
    target=_cap_loss(original_top,bottom,tri) if volume_from_depth else previous_volume
    if target<=0:raise ValueError('Selected top/bottom surfaces enclose no positive volume')
    top_at=lambda alpha:bottom+alpha*(original_top-bottom)
    volume=lambda alpha:_cap_loss(top_at(alpha),bottom,tri)
    lo,hi=0.,1.
    while volume(hi)<target:hi*=1.5
    for _ in range(52):
        mid=(lo+hi)/2
        if volume(mid)<target:lo=mid
        else:hi=mid
    factor=(lo+hi)/2;top=top_at(factor);vertices=np.vstack([top,bottom])
    observed=np.r_[np.ones(len(tri),bool),np.zeros(len(tri)+len(sides),bool)]
    bottoms=np.r_[np.zeros(len(tri),bool),np.ones(len(tri),bool),np.zeros(len(sides),bool)]
    # Extend food texels across the texture border; do not enlarge the mask.
    _,near=distance_transform_edt(~photo_mask,return_indices=True)
    tex=source.copy();band=(distance_transform_edt(~photo_mask)<=3)&~photo_mask
    tex[band]=source[near[0,band],near[1,band]]
    rgb=np.stack([map_coordinates(tex[...,k].astype(float),[uv[:,1]-.5,uv[:,0]-.5],order=1,mode='nearest') for k in range(3)],-1)
    colors=np.vstack([rgb*.85,rgb*.85*.8]).astype(np.float32)
    payload=dict(vertices_source=vertices,faces=faces,source_uv=np.vstack([uv,uv]),
                 observed_faces=observed,bottom_faces=bottoms,top_source=top,
                 underside_source=bottom,transform=old_payload['transform'].copy(),
                 colors=colors,texture=tex)
    payload['corner_normals_source']=corner_normals(payload)
    all_edges=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    _,edge_counts=np.unique(np.sort(all_edges,axis=1),axis=0,return_counts=True)
    if not np.all(edge_counts==2):raise ValueError('Continuous entity is not a closed two-manifold mesh')
    loss=volume(factor);v=triangle_volume(vertices,faces)
    moved=vertices@carry_pose[:3,:3].T+carry_pose[:3,3]
    carried=triangle_volume(moved,faces)
    if max(abs(v-target),abs(carried-loss))/target>1e-8:raise ValueError('Shared-entity volume invariant failed')
    digest=hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
    report=dict(entity_sha256=digest,representation='Continuous photographic contour; closed camera-ray frustum',
                vertices=len(vertices),triangles=len(faces),boundary_vertices=len(pslg['vertices']),
                source_removed_volume=loss,carried_mesh_volume=carried,previous_removed_volume=previous_volume,
                volume_origin='inferred selected depth surfaces' if volume_from_depth else 'previous removed entity',
                relative_source_load_gap=abs(loss-carried)/target,relative_amount_change=abs(v-previous_volume)/previous_volume,
                thickness_factor=factor,closed_edge_incidence_two=True,source_bottom_height=bottom_height,
                contour_sigma_source_px=contour_sigma,contour_approximation_source_px=.12,
                limitations=['Hidden walls and thickness are inferred; no measured food mass',
                             'Legacy height grid remains a planning reference; source loss is now the paired continuous depth surfaces'])
    return payload,report


def source_exposure(source,old_after,old_cavity,payload,state,supersampling=4):
    """Exposure coverage comes from the bottom cap of this very same entity."""
    from foodstateedit.video.contour_render import raster_depth_normal,area_down
    h,w=source.shape[:2];ss=supersampling;K=np.diag([ss,ss,1.])@state['intrinsics']
    depth,_=raster_depth_normal(payload['vertices_source'],payload['faces'][payload['bottom_faces']],K,w*ss,h*ss)
    coverage=area_down(np.isfinite(depth).astype(np.float32),w,h)
    _,near=distance_transform_edt(~old_cavity,return_indices=True)
    donor=old_after[near[0],near[1]]
    support=np.where(old_cavity[...,None],old_after,donor)
    after=np.uint8(np.clip(source*(1-coverage[...,None])+support*coverage[...,None],0,255))
    yy,xx=np.mgrid[:h,:w];rays=np.stack([xx+.5,yy+.5,np.ones((h,w))],-1)@np.linalg.inv(state['intrinsics']).T
    n=state['T_plate'][:3,2];p=state['T_plate'][:3,3]
    bottom_local=(payload['underside_source']-p)@state['T_plate'][:3,:3]
    z=(p@n+float(np.median(bottom_local[:,2])))/(rays@n)
    updated=dict(state);updated['after_depth']=np.where(coverage>.5,z,state['original_depth'])
    updated['continuous_coverage']=coverage
    updated['continuous_vertices_source']=payload['vertices_source']
    updated['continuous_faces']=payload['faces']
    return after,coverage,updated
