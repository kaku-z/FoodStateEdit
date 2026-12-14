"""Bound a missing underside from one photo, preserving the observed surface and fork chords."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from run_pickup_scene import axial_depth,triangle_volume,load,read,save,sha,cv2,prepare
from ray_lift import project,solid_center
from foodstateedit.utensils.natural_motion import apply


def normal_field(x,faces):
    t=x[faces]
    raw=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    length=np.linalg.norm(raw,axis=1)
    assert length.min()>1.e-14
    normal=raw/length[:,None]
    value=np.zeros_like(x)
    for i in range(3):
        p=t[:,i]
        a,b=t[:,(i+1)%3]-p,t[:,(i+2)%3]-p
        angle=np.arctan2(length,(a*b).sum(1))
        np.add.at(value,faces[:,i],angle[:,None]*normal)
    used=np.unique(faces)
    assert np.linalg.norm(value[used],axis=1).min()>1.e-8
    value[used]/=np.linalg.norm(value[used],axis=1,keepdims=True)
    field=value[faces]
    # Keep a nonzero face term even at a concave edge.
    field=.75*field+.25*normal[:,None]
    return field/np.linalg.norm(field,axis=2,keepdims=True)


def round_back(F,K,W,plane,relative,tips):
    a,b=F['top_source'],F['underside_source']
    n=len(a)
    assert np.array_equal(np.vstack([a,b]),F['vertices_source'])
    p=project(a,K)
    assert abs(project(b,K)-p).max()<1.e-6 and np.all(b[:,2]>a[:,2])
    tri=F['faces']
    j=F['observed_faces']
    floor=F['bottom_faces']
    top=tri[j]
    assert np.array_equal(np.sort(top,1),np.sort(tri[floor]-n,1))
    border=np.unique(tri[~(j|floor)]%n)
    d=cKDTree(p[border]).query(p)[0]
    edges=np.concatenate([top[:,[i,(i+1)%3]] for i in range(3)])
    i,k=np.unique(np.sort(edges,axis=1),axis=0).T
    length=np.linalg.norm(p[i]-p[k],axis=1)
    assert np.min(length)>0
    # Hold the vertices whose incident faces can contain the fork's embedded axis.
    profile=axial_depth(apply(np.linalg.inv(relative),F['vertices_source'])/W,tri,tips)
    assert np.count_nonzero(np.array(profile)>.015)>=2
    t=np.linspace(0.,1.,80)
    chords=np.repeat(tips[:,None,:],len(t),axis=1)
    chords[:,:,0]-=np.outer(np.array(profile)+.002,t)
    axis=project(apply(relative,chords.reshape(-1,3)*W),K)
    rnear=cKDTree(axis).query(p)[0]
    face_r=np.zeros(n)
    np.maximum.at(face_r,i,length)
    np.maximum.at(face_r,k,length)
    lock=rnear<face_r+.006*W*K[0,0]/a[:,2]
    P,Q,R=p[top].transpose(1,0,2)
    u,v=Q-P,R-P
    area=.5*abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    wt=np.bincount(top.ravel(),np.repeat(area/3.,3),minlength=n)
    radius=np.sqrt(area.sum()/np.pi)
    span=K[0,0]*(b[:,2]-a[:,2])/b[:,2]
    width=np.minimum(.47*radius,.55*span)
    assert np.all(width>0.) and np.all(wt>0)
    contact=(d>=width)|lock
    assert np.count_nonzero(contact)>8 and np.count_nonzero(~contact)>8
    # Rounded lower flank, with a variable return width and an exact support plateau.
    q=np.minimum(1.,d/width)
    target=.85*(1.-np.sqrt(q*(2.-q)))
    w=1./(1.+(length/np.median(length))**2)
    D=coo_matrix((np.r_[w,w,-w,-w],(np.r_[i,k,i,k],np.r_[i,k,k,i])),shape=(n,n)).tocsr()
    A=diags(wt,format='csr')+(.055*radius)**2*D
    fixed=contact|(d==0)
    g=np.zeros(n)
    g[~lock&(d==0)]=.85
    free=~fixed
    assert free.sum()>0
    g[free]=spsolve(A[free][:,free],(wt*target-A@g)[free])
    assert g.min()>=0 and g.max()<=.85+1.e-9 and np.max(abs(g[contact]))==0
    assert abs((A@g-wt*target)[free]).max()<1.e-7
    # Reciprocal z is affine in screen space on each projected triangle.
    underneath=b.copy()
    use=g>0
    underneath[use]/=(1.+g[use,None]*(b[use,2:]/a[use,2:]-1.))
    position=np.vstack((a,underneath))
    assert np.all(underneath[:,2]>a[:,2]) and np.all(underneath[:,2]<=b[:,2])
    assert np.abs(project(underneath,K)-p).max()<1.e-7
    normals=F['corner_normals_source'].copy()
    normals[~j]=normal_field(position,tri[~j])
    shape=dict(F,vertices_source=position,underside_source=underneath,corner_normals_source=normals)
    after=axial_depth(apply(np.linalg.inv(relative),position)/W,tri,tips)
    assert np.max(abs(np.array(after)-profile))<1.e-8,(profile,after)
    center=solid_center(shape)
    axis2=plane[:3,:2]
    support=ConvexHull(((underneath[contact]-center)@axis2)/W)
    margin=-support.equations[:,-1].max()
    assert margin>0.,margin
    v0,v1=[triangle_volume(x,tri) for x in (F['vertices_source'],position)]
    assert v0>v1>0
    return shape,dict(radius_px=radius,depth_px_median=float(np.median(span)),free=int(free.sum()),
        axis_locks=int(lock.sum()),plate=int(contact.sum()),protected_border=int(lock[border].sum()),
        border=len(border),volume_ratio=v1/v0,volume_before=v0,volume_after=v1,
        centroid_shift_W=float(np.linalg.norm(center-solid_center(F))/W),support_margin_W=float(margin),
        axis_before=profile,axis_after=after,underside_delta_l1=float(abs(underneath-b).mean()))

def build(src,base,out):
    keys,x,s,target=prepare(src,'fork',out)
    motion=load(base/'motion.npz')
    assert motion['poses_camera'].shape==(65,4,4)
    material=s['model']
    relative=np.linalg.solve(motion['material_poses_camera'][30],motion['poses_camera'][30])
    K=np.diag([5/3,5/3,1.])@x['K']
    new,summary=round_back(material,K,s['W'],x['plate'],relative,s['fork_tips'])
    assert summary['underside_delta_l1']>0.
    np.savez_compressed(out/'back.npz',**new)
    summary.update(geometry=keys,sha256=sha(out/'back.npz'))
    save(out/'shape.json',summary)
    print(out.name,summary,flush=True)


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    build(*map(Path,sys.argv[1:]))
