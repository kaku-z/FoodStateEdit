"""Retiming the withdrawal by one projected food radius. Pose and binding stay coupled."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation, RotationSpline
from .natural_motion import apply, project


def retime(tr,vertices,area,K,n,width,first_radius_s):
    P=tr['poses_camera'].copy()
    M=tr['material_poses_camera'].copy()
    assert len(P)==len(M)==33 and tr['load_attached'].argmax()==15
    center=vertices.mean(0)
    radius=np.sqrt(area/np.pi)
    base=np.linalg.solve(P[15],M[15])
    path=M[15:32,:3,:3]@center+M[15:32,:3,3]
    u=np.linspace(0,1,len(path))
    assert (np.diff(path@n)>-1e-9).all()
    start=project(path[0],K)
    # Interpolate planar motion with stationary endpoints. The original normal
    # height law has an exactly flat final segment.
    axes=path-(path@n)[:,None]*n
    position=CubicSpline(u,axes,bc_type='clamped')
    angles=RotationSpline(u,Rotation.from_matrix(P[15:32,:3,:3]))
    def path_at(t):
        v=np.clip(t/.83,0,1)
        h=path[0]@n+.158*width*v**3*(10-15*v+6*v*v)
        return position(t)+np.asarray(h)[...,None]*n
    assert np.max(np.abs(path_at(u)-path))<1e-7
    def arrive(q):
        return np.linalg.norm(project(path_at(q),K)-start)-radius
    ref=brentq(arrive,0,1)
    target=first_radius_s*12/16
    a=(ref-target)/(target*(1-ref))
    assert a>0 and a<4,(a,ref,target)
    # A monotone rational clock: g(0)=0, g(target)=ref, g(1)=1.
    t=u*(1+a)/(1+a*u)
    assert np.all(np.diff(t)>0) and abs(arrive(target*(1+a)/(1+a*target)))<1.e-6
    R=angles(t).as_matrix()
    P[16:31,:3,:3]=R[1:-1]
    P[16:31,:3,3]=path_at(t[1:-1])-R[1:-1]@apply(base,center)
    M[16:31]=P[16:31]@base
    assert np.allclose(np.linalg.solve(P[15:],M[15:]),base,atol=1.e-9,rtol=0)
    for value,old in [(P,tr['poses_camera']),(M,tr['material_poses_camera'])]:
        assert np.array_equal(value[:16],old[:16]) and np.array_equal(value[31:],old[31:])
    stats=dict(radius=radius,before_s=float(ref*16/12),after_s=first_radius_s,clock=float(a),
               max_px_12=float(np.linalg.norm(np.diff(project(path_at(t),K),axis=0),axis=1).max()))
    return dict(tr,poses_camera=P,material_poses_camera=M),stats
