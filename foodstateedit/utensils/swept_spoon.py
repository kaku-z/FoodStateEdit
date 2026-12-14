"""A finite-slope metal lip. Use the same shell for support and rasterization."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline
from .geometry import mesh,merge,METAL,SpoonSpec
from .formed_steel import rounded_bar,steel_normals
from .contact_actions import smooth
from .support_hull import shell_envelope,boundary
from .natural_motion import apply
from .rolling_contact import tilt,solid_center
from .vertical_clearance import separation_cam


def spoon_shell(W,depth=.031):
    s=SpoonSpec()
    a,b=s.bowl_a,s.bowl_b
    r=np.linspace(.1,1,10)
    gauge=.0028-.0019*r**4
    radius=np.r_[r,1.003,r[::-1]]
    z=np.r_[depth*r**2,depth-gauge[-1]/2,(depth*r**2-gauge)[::-1]]
    count=48
    theta=2*np.pi*np.arange(count)/count
    rings=np.stack([a*radius[:,None]*np.cos(theta),b*radius[:,None]*np.sin(theta),
                    np.broadcast_to(z[:,None],(len(z),count))],-1)
    v=np.vstack([[0,0,0],rings.reshape(-1,3),[0,0,-.0028]])
    f=[]
    last=len(v)-1
    for i in range(count):
        j=(i+1)%count
        f.extend([[0,i+1,j+1],[last,last-count+j,last-count+i]])
        for k in range(len(radius)-1):
            p,q=1+k*count+i,1+k*count+j
            f.extend([[p,p+count,q+count],[p,q+count,q]])
    f=np.asarray(f)
    edges,freq=np.unique(np.sort(np.vstack([f[:,[i,(i+1)%3]] for i in range(3)]),1),axis=0,return_counts=True)
    assert np.all(freq==2) and len(v)-len(edges)+len(f)==2
    x=np.array([.115,.120,.129,.146,.175,.20,.24,.32,.46,.57,.63,.68,.693,.696])
    half=np.array([.021,.021,.018,.014,.011,.010,.011,.012,.015,.018,.019,.016,.008,.002])
    h=depth-.002+(.044*smooth((x-.115)/.58))+.007*np.sin(np.pi*(x-.115)/.58)
    handle=rounded_bar(x,np.zeros_like(x),h,half,.0033+.0007*smooth((x-.32)/.24),np.full_like(x,.0020))
    return steel_normals(merge(mesh(v,f,METAL),handle),W)


def entering_lip(cam,tool,p):
    assert cam['kind']=='spoon'
    W=cam['W']
    plate=cam['axes']
    n=plate[:,2]
    o=cam['origin']
    assert p.shape==(16,4,4) and np.allclose(p[14],p[15])
    control=np.arange(16)
    path=RotationSpline(control,Rotation.from_matrix(p[:16,:3,:3]))
    pos=PchipInterpolator(control,(p[:16,:3,3]-o)@plate[:,:2],axis=0)
    old_min=np.array([(T[:3,3]-o)@n+np.min(cam['mesh']['vertices']@(T[:3,:3].T@n)) for T in p[:8]])/W
    assert np.all(old_min>0)
    clearance=PchipInterpolator(np.arange(9),np.r_[old_min-old_min[-1]+.0002,.0002])
    def insert(t):
        assert 0<=t<=14
        R=path(t).as_matrix()
        h=W*float(clearance(min(t,8.)))-np.min(tool['vertices']@(R.T@n))
        P=np.eye(4)
        P[:3,:3]=R
        P[:3,3]=o+plate[:,:2]@pos(t)+n*h
        return P
    return insert


def lip_path(cam,tool):
    p=cam['tr']['poses_camera']
    assert p.shape==(33,4,4)
    insert=entering_lip(cam,tool,p[:16])
    relative=np.linalg.solve(p[14],insert(14))
    def pose(t):
        if t<=14:
            return insert(t)
        assert t<=32
        u=min(31,int(t))
        T=np.eye(4)
        T[:3,:3]=cam['path'](t).as_matrix()
        T[:3,3]=p[u,:3,3]*(u+1-t)+p[u+1,:3,3]*(t-u)
        return T@relative
    return pose


def full_support(cam,tool):
    """Convert any higher side-wall constraint to its equivalent footprint height."""
    gap=separation_cam(cam,tool)
    U,W,O=cam['axes'],cam['W'],cam['origin']
    def full(camera,B,B1,outline,R,P,mesh):
        assert camera is cam and mesh is tool
        rows=shell_envelope(cam,B,B1,outline,R,P,tool)
        M=np.eye(4)
        M[:3,:3]=R
        M[:3,3]=B1-R@B
        dz,x,y=gap(P,M)
        normal=U.T@R@U[:,2]
        assert normal[2]>.6
        underside=(rows@normal).max()/normal[2]
        if dz>underside+1.e-9:
            xy=np.array([x,y])-(B1-O)@U[:,:2]/W
            H=dz-(xy@normal[:2])/normal[2]
            rows=np.vstack([rows,[xy[0],xy[1],H]])
        return rows
    return full


def glide(cam,tool,*,path=lip_path,speed=1.4,bending=7.,moment=0.):
    from .rolling_contact import fit_tilt
    pose=path(cam,tool)
    separation=separation_cam(cam,tool)
    support=full_support(cam,tool)
    W=cam['W'];U=cam['axes'];n=U[:,2];basis=U[:,:2]
    F=cam['food'];outline=boundary(F)
    C=solid_center(F)
    d=(C-cam['origin'])@n
    assert 0<d<.2*W
    B=C-d*n
    offsets=F['underside_source']-B
    assert np.max(np.abs(offsets@n))<1.e-6*W
    r=.35*np.linalg.norm(np.ptp(offsets@basis,axis=0))
    ux=(pose(7.)[:3,3]-B)@basis
    toe=offsets[np.argmax(offsets@basis@ux)]
    def center(R):
        return B+basis@(basis.T@(toe-R@toe))
    ts=np.arange(6.5,14.01,1/8)
    tr=[pose(t) for t in ts]
    a=np.zeros((len(ts),2))
    steps=[]
    for step in range(8):
        rotations=tilt(U,a)
        parts=[support(cam,B,center(R),outline,R,T,tool) for R,T in zip(rotations,tr,strict=True)]
        width=max(map(len,parts))
        X=np.zeros((len(ts),width,2))
        H=np.full((len(ts),width),-np.inf)
        for j,(R,row) in enumerate(zip(rotations,parts,strict=True)):
            X[j,:len(row)]=row[:,:2]@np.linalg.inv(basis.T@R.T@basis)*W/r
            H[j,:len(row)]=row[:,2]*W/r
        active=H.max(1)>0
        assert active[-1] and np.count_nonzero(np.diff(active))==1
        gravity=rotations@n@basis*d/r
        if moment:
            gravity=np.einsum('ti,tij->tj',gravity,np.linalg.inv(basis.T@rotations.transpose(0,2,1)@basis))
        b=fit_tilt(X,H,a,active,center=gravity,speed=speed,bending=bending,moment=moment)
        steps.append(float(abs(b-a).max()))
        a+=.72*(b-a)
    assert 0<steps[0] and steps[-1]<steps[0]
    # Locate the first overlap with the resting food, rather than starting the
    # roll at the previous spline knot where no metal can touch the food.
    onset=int(active.argmax())
    lo,hi=ts[0],ts[onset]
    assert separation(pose(lo),np.eye(4))[0]<0 and separation(pose(hi),np.eye(4))[0]>0
    for _ in range(26):
        t=.5*(lo+hi)
        if separation(pose(t),np.eye(4))[0]>0:
            hi=t
        else:
            lo=t
    assert ts[0]<lo<ts[onset]
    spline=PchipInterpolator(np.r_[lo,ts[onset:]],a[onset-1:],axis=0,extrapolate=False)
    def seated(t):
        P=pose(t)
        R=tilt(U,spline(t))
        B1=center(R)
        M=np.eye(4)
        M[:3,:3]=R
        M[:3,3]=B1-R@B
        plate_height=-np.min((apply(M,F['vertices_source'])-cam['origin'])@n)/W
        lip_height=separation(P,M)[0]
        assert np.isfinite(lip_height)
        M[:3,3]+=max(plate_height,lip_height)*W*n
        return M
    rigid=np.linalg.solve(tr[-1],seated(14.))
    def sample(t):
        P=pose(t)
        if t<=lo:
            return tool,P,np.eye(4)
        if t<14.:
            return tool,P,seated(t)
        return tool,P,P@rigid
    return sample,dict(angle_sine=a.tolist(),t12=ts.tolist(),max_fixed_point_change=steps,speed=speed,
                       bending=bending,moment=moment,joint=rigid.tolist(),start_contact=float(hi))
