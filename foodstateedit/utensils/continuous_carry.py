"""Match velocity at the approach/pierce boundary and keep a single rigid link."""
import numpy as np
from scipy.interpolate import BPoly,CubicSpline
from scipy.spatial.transform import Rotation
from .natural_motion import apply
from .projected_pickup import pose
from .contact_actions import smooth


def pierce(cam):
    assert cam['kind']=='fork'
    W=cam['W'];tr=cam['tr']['poses_camera']
    path=tr[:,:3,3]/W
    R=tr[9,:3,:3]
    direction=R[:,0]
    assert np.allclose(tr[9:15,:3,:3],R)
    stroke=path[14]-path[9]
    assert np.allclose(stroke,direction*.075)
    # The first two image-space samples set the incoming velocity. At 9 the
    # velocity is axial, not zero. At 14 there is a true dwell before transport.
    vel=(-3*path[0]+4*path[1]-path[2])*.5
    zero=np.zeros(3)
    d=stroke/5
    curve=BPoly.from_derivatives([0.,9.,14.],[[path[0],vel,zero],[path[9],d,zero],[path[14],zero,zero]])
    hand=Rotation.from_matrix(R.T@tr[0,:3,:3]).as_rotvec()
    def sample(t):
        assert 0<=t<=15.
        rot=R@Rotation.from_rotvec(hand*(1-smooth(t/9.))).as_matrix()
        point=W*curve(min(14.,t))
        return cam['mesh'],pose(rot,point),np.eye(4)
    return sample


def carry(cam,engage):
    # Interpolate the 3-D centre rather than the camera-origin translation.
    W=cam['W']
    tr=cam['tr']['material_poses_camera']
    # At the start of transport the spoon has already lifted the load onto
    # the bowl. Compose only the motion following that pose, once.
    G=tr@np.linalg.inv(tr[15])
    T=G[15:32]
    assert np.allclose(T[0],np.eye(4)) and np.allclose(T[-1],G[32])
    V=cam['food']['vertices_source']
    C=V.mean(0)
    cart=T[:,:3,:3]@C+T[:,:3,3]
    vec=Rotation.from_matrix(T[:,:3,:3]).as_rotvec()
    assert np.linalg.norm(vec,axis=1).max()<np.pi/2
    interp=CubicSpline(np.arange(15.,32.),np.c_[cart,vec],bc_type='clamped')
    tool,P,F=engage(15.)
    link=np.linalg.solve(P,F)
    def sample(t):
        assert 0<=t<=32
        if t<15:
            return engage(t)
        b=interp(min(31.,t))
        R=Rotation.from_rotvec(b[3:]).as_matrix()
        G=pose(R,b[:3]-R@C)
        lift=G@P
        return tool,lift,lift@link
    for j in range(15,33):
        _,tool_pose,M=sample(j)
        assert np.allclose(tool_pose,G[j]@P,atol=W*1.e-9,rtol=0)
        assert np.allclose(M,G[j]@F,atol=W*1.e-9,rtol=0)
    return sample
