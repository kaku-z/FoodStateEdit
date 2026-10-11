"""A food-reflection colour prior for the known steel surface.

The environment outside the moved food is assumed neutral. This bounds a
material hypothesis; it does not recover a measured HDR environment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


def trace(folder,geometry_folder):
    import trimesh
    data=np.load(geometry_folder/'geometry.npz');info=json.loads((geometry_folder/'geometry.json').read_text())['spoon']
    mesh=trimesh.load(geometry_folder/'lifted_food.ply',process=False)
    source=np.asarray(Image.open(folder/'source.png').convert('RGB')).astype(float)
    selected=np.asarray(Image.open(folder/'source_mask.png'))>127
    inner=distance_transform_edt(selected)>3;_,nearest=distance_transform_edt(~inner,return_indices=True)
    colours=np.concatenate([source[selected],source[nearest[0],nearest[1]][selected]*.72])
    depth=data['spoon_depth'];K=data['intrinsics'];h,w=depth.shape
    axes=np.asarray(info['bowl_axes_camera']);center=np.asarray(info['bowl_center_camera']);a,b=info['radius_ab']
    yy,xx=np.indices((h,w));rays=np.stack([xx+.5,yy+.5,np.ones((h,w))],-1)@np.linalg.inv(K).T
    xyz=rays*depth[...,None];q=(xyz-center)@axes
    visible=np.asarray(Image.open(folder/'spoon_mask.png'))>127
    # Coverage uses area downsampling while depth uses a point sample. A rim
    # pixel can therefore be covered but have background (zero) sample depth.
    sample=visible&(depth>0)&np.isfinite(depth)&((q[...,0]/a)**2+(q[...,1]/b)**2<1.08)&(yy%2==0)&(xx%2==0)
    points=xyz[sample];local=q[sample]
    normal=np.c_[-2*info['bowl_curvature_height']*local[:,0]/a**2,
                  -2*info['bowl_curvature_height']*local[:,1]/b**2,np.ones(len(points))]@axes.T
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    toward=-points/np.linalg.norm(points,axis=1,keepdims=True)
    reflected=2*(normal*toward).sum(-1)[:,None]*normal-toward
    origins=points+normal*(a*2e-4);tracer=trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    count=np.zeros(len(points));colour=np.zeros((len(points),3))
    for u,v in [(0,0),(.06,0),(-.06,0),(0,.06),(0,-.06)]:
        directions=reflected+u*axes[:,0]+v*axes[:,1];directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        for start in range(0,len(points),2048):
            hits,ids,faces=tracer.intersects_location(origins[start:start+2048],directions[start:start+2048],multiple_hits=False)
            if len(ids):
                weights=trimesh.triangles.points_to_barycentric(mesh.triangles[faces],hits)
                rgb=(colours[mesh.faces[faces]]*weights[...,None]).sum(1)
                count[start+ids]+=1;colour[start+ids]+=rgb
    sparse=np.zeros((h,w));sparse[sample]=count/5
    support=gaussian_filter(sample.astype(float),1.3)
    confidence=gaussian_filter(sparse,1.3)/np.maximum(support,1e-6)
    confidence[~visible]=0
    rgb=np.zeros((h,w,3));rgb[sample]=colour/np.maximum(count,1)[:,None]
    hit=np.zeros((h,w));hit[sample]=count>0
    denominator=gaussian_filter(hit,1.3)
    rgb=gaussian_filter(rgb,(1.3,1.3,0))/np.maximum(denominator[...,None],1e-6)
    # Mix reflected food radiance with an explicit neutral unresolved environment.
    prior=155*(1-.8*confidence[...,None])+.8*confidence[...,None]*rgb
    Image.fromarray(np.uint8(np.clip(prior,0,255))).save(folder/'metal_color_prior.png')
    Image.fromarray(np.uint8(np.clip(confidence,0,1)*255)).save(folder/'food_reflection_confidence.png')
    record=dict(sampled_spoon_pixels=int(sample.sum()),food_hit_ray_fraction=float(count.sum()/max(1,len(count)*5)),
        rough_reflection_samples=5,environment='Neutral unresolved environment plus moved-food colour seen along reflected camera rays',
        food_colour='Source observed RGB at corresponding top vertices; inferred darker underside colour',
        role='Bound steel chromaticity while retaining generated luminance. Does not validate photorealism or measured illumination.')
    (folder/'reflection_prior.json').write_text(json.dumps(record,indent=2));print(folder.name,json.dumps(record),flush=True)


def constrain_chroma(generated,prior,spoon,limit=.10):
    # Colour is regularized in log-chromaticity, not by replacing rendered RGB.
    log=np.log(np.maximum(generated,0)+5);chroma=log-log.mean(-1,keepdims=True)
    plog=np.log(prior.astype(float)+5);pchrom=plog-plog.mean(-1,keepdims=True)
    residual=chroma-pchrom
    projected=pchrom+limit*np.tanh(residual/limit)
    ratios=np.exp(projected);ratios/=ratios.mean(-1,keepdims=True)
    material=generated.mean(-1,keepdims=True)*ratios
    weight=np.clip(distance_transform_edt(spoon)/3,0,1)[...,None]
    result=generated*(1-weight)+material*weight
    return result,dict(log_chromaticity_residual_scale=limit,material_blend_pixels=3,
        mean_absolute_rgb_adjustment=float(np.abs(result-generated)[spoon].mean()),
        luminance='Per-pixel RGB mean preserved before output clipping',
        assumption='Steel reflection colour follows the explicit food-reflection prior with a neutral unresolved environment.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--geometry-root',type=Path,required=True);p.add_argument('--cases',nargs='+');a=p.parse_args()
    for folder in sorted(a.root.iterdir()):
        if a.cases and folder.name not in a.cases:continue
        if (folder/'geometry.npz').exists():trace(folder,a.geometry_root/folder.name)


if __name__=='__main__':main()
