"""Close two rigid, staggered sticks on the unchanged surface in plate coordinates."""
import numpy as np
from numba import njit
from foodstateedit.utensils.balanced_pinch import jaw_model, clearance
from foodstateedit.utensils.projected_pickup import pose, occlusion
from foodstateedit.utensils.shaft_obstacles import column_gap
from foodstateedit.utensils.geometry import ChopsticksSpec
from force_geometry import frames, LIMIT, _right_margin, _normals
from force_boundary import edge


# q = yaw, pitch, roll, longitudinal positions of the two tips, their heights.
# Longitudinal positions are positive toward the working end (left on screen).
LO = np.array([-52., 25., -12., -.055, -.055, .010, .010])
HI = np.array([ 56., 61.,  12.,  .055,  .055, .045, .045])
MAX_SLIDE = .040
MAX_SKEW = .065
S = ChopsticksSpec()
assert (S.length,S.back_half_spacing,S.back_lift,S.tip_radius,S.back_radius)==(.9,.03,.02,.009,.017)


@njit(cache=True)
def _envelope(points,s,h,a,b,c,side):
    """First lateral hit of the entire taper, including its round end.

    For each point the squared lateral reach at shaft fraction t is
    A - B*(t-m)^2. Optimise its signed endpoint over t in [0,1].
    """
    B = a*a+b*b-.008**2
    assert B>.5
    factor = -side*c/np.sqrt(B*(B+c*c))
    best = -np.inf
    idx = -1
    for k in range(len(points)):
        u = points[k,0]-s
        z = points[k,2]-h
        if u>.018 or z<-.018:
            continue
        m = (a*u+b*z+.009*.008)/B
        A = B*m*m+.009**2-u*u-z*z
        if A<0.:
            continue
        t = min(1.,max(0.,m+factor*np.sqrt(A)))
        D = A-B*(t-m)**2
        if D>=0.:
            y = side*(points[k,1]-t*c)+np.sqrt(D)
            if y>best:
                idx,best = k,y
    return idx,side*best


@njit(cache=True)
def _rod(delta,side):
    """Tilt about the lateral axis, preserving each native jaw's length and back height."""
    lift = .02 if side>0 else 0.
    z = lift-side*.5*delta[2]
    x = -np.sqrt(.9**2+lift*lift-z*z)
    return np.array([x,side*(.03-.5*delta[1]),z])


@njit(cache=True)
def _close(raw,rotations,bases,q,tol,max_iter):
    out = np.zeros((len(q), 5))
    points = np.empty_like(raw)
    for i in range(len(q)):
        R = rotations[i]
        F = bases[i]
        for k in range(len(raw)):
            for j in range(3):
                points[k,j] = raw[k,0]*F[0,j]+raw[k,1]*F[1,j]+raw[k,2]*F[2,j]
        ds = q[i,4]-q[i,3]
        dh = q[i,6]-q[i,5]
        FR = F.T@R
        sep = .10
        for it in range(max_iter):
            delta = ds*FR[0]+sep*FR[1]+dh*FR[2]
            v0 = FR@_rod(delta,-1.)
            v1 = FR@_rod(delta,1.)
            i0,minus = _envelope(points,q[i,3],q[i,5],v0[0],v0[2],v0[1],-1.)
            i1,plus = _envelope(points,q[i,4],q[i,6],v1[0],v1[2],v1[1],1.)
            if min(i0,i1)<0 or plus<=minus or plus-minus>.32:
                break
            if abs(plus-minus-sep)<tol:
                out[i,0] = plus-minus
                out[i,1] = .5*(plus+minus)
                out[i,2] = i0
                out[i,3] = i1
                out[i,4] = it+1
                break
            sep = plus-minus
    return out


@njit(cache=True)
def _shape(deltas):
    rods = np.empty((len(deltas),2,2,3))
    for i in range(len(deltas)):
        for j in range(2):
            sign = 2.*j-1.
            rods[i,j,0] = sign*.5*deltas[i]
            rods[i,j,1] = rods[i,j,0]+_rod(deltas[i],sign)
    return rods


@njit(cache=True)
def _obstacles(Q,rods):
    ans = np.empty((len(rods),2))
    for i in range(len(rods)):
        for j in range(2):
            ans[i,j] = column_gap(Q,rods[i,j,0],rods[i,j,1])
    return ans


def _rotation(first,last):
    assert abs(np.linalg.norm(first)-np.linalg.norm(last))<1.e-12
    x = first/np.linalg.norm(first)
    y = last/np.linalg.norm(last)
    a,b,c = np.cross(x,y)
    A = np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])
    R = np.eye(3)+A+A@A/(1.+x@y)
    assert np.allclose(R@first,last,rtol=0.,atol=1.e-13) and abs(np.linalg.det(R)-1.)<1.e-13
    return R


def jaws(rods):
    lateral = rods[1,0,1]-rods[0,0,1]-.018
    pair = []
    for rod,sign in zip(rods,(-1,1),strict=True):
        m,old = jaw_model(lateral,sign,LIMIT)
        R = _rotation(old[1]-old[0],rod[1]-rod[0])
        vertices = (m['vertices']-old[0])@R.T+rod[0]
        assert np.allclose(vertices[37:49].mean(0),rod[0]) and np.allclose(vertices[-1],rod[1])
        pair.append((dict(m,vertices=vertices),rod))
    return pair


def screen(d,q,level=2):
    """Return aligned arrays of endpoints passing the geometric screening tests."""
    assert q.ndim==2 and q.shape[1]==7 and np.all((q>=LO)&(q<=HI))
    assert level in (2,9,13)
    info = {'proposed':len(q)}
    if not len(q):
        return None, info
    raw = d.raw[level]
    R = frames(d.n,np.column_stack([q[:,:3],np.zeros((len(q),2))]))[0]
    f = R[:,:,0]-(R[:,:,0]@d.n)[:,None]*d.n
    f /= np.linalg.norm(f,axis=1,keepdims=True)
    l = np.cross(d.n,f)
    F = np.stack([f,l,np.broadcast_to(d.n,f.shape)],axis=2)
    coarse = level==2
    data = _close(raw,R,F,q,1.e-4 if coarse else 2.e-10,5 if coarse else 14)
    ds,dh = q[:,4]-q[:,3], q[:,6]-q[:,5]
    offset = f*ds[:,None]+l*data[:,:1]+d.n*dh[:,None]
    delta = np.einsum('ni,nij->nj',offset,R)
    width = np.linalg.norm(delta,axis=1)-.018
    limit = LIMIT-(.007 if coarse else 0.)
    ok = (data[:,0]>0.)&(width>.037)&(width<limit)&(delta[:,1]>.018+S.min_grip)
    ok &= (np.abs(delta[:,0])<=MAX_SLIDE)&(np.abs(delta[:,2])<=MAX_SKEW)
    info['closure'] = int(ok.sum())
    if not ok.any():
        return None,info
    R,q,f,l,data,delta,width = [z[ok] for z in (R,q,f,l,data,delta,width)]
    offset = f*q[:,3:5].mean(1)[:,None]+l*data[:,1:2]+d.n*q[:,5:7].mean(1)[:,None]
    X = d.base+offset*d.W
    rods = _shape(delta)
    pair = raw[data[:,2:4].astype(int)]
    sec = (pair-offset[:,None])@R
    tip = sec-rods[:,:,0]
    axis = sec[:,1]-sec[:,0]
    size = np.linalg.norm(axis,axis=1)
    assert size.min()>0.
    axis /= size[:,None]
    normals = _normals(sec,rods)
    agreement = np.column_stack([(normals[:,0]*axis).sum(1),-(normals[:,1]*axis).sum(1)])
    align = agreement.min(1)
    cut = (tip[:,:,0].min(1)>=-.052)&(tip[:,:,0].max(1)<=.004)
    cut &= align>=(.58 if coarse else .70)
    info['section'] = int(cut.sum())
    if not cut.any():
        return None,info
    cross = edge(d,X,R[:,:,0])
    world = rods.reshape(-1,4,3) @ R.transpose(0,2,1)*d.W+X[:,None]
    exit_margin = _right_margin(d.K,world)
    cut &= (cross>42.)&(cross<443.)&(exit_margin>(-5. if coarse else 0.))
    info['camera'] = int(cut.sum())
    if not cut.any():
        return None,info
    plate = ((world-d.cam['origin'])@d.cam['axes']/d.W).reshape(-1,2,2,3)
    assert np.allclose(plate[:,:,0,2],q[:,5:7])
    gaps = np.full((len(plate),2),-np.inf)
    gaps[cut] = _obstacles(d.Q[::19],plate[cut])
    cut &= gaps.min(1)>=.001
    if cut.any():
        gaps[cut] = _obstacles(d.Q,plate[cut])
        cut &= gaps.min(1)>=.001
    info['clear'] = int(cut.sum())
    if not cut.any():
        return None, info
    C = np.einsum('ni,nij->nj',(d.center-d.base)/d.W-offset,R)
    nlocal = d.n@R
    lever = C-sec[:,0]
    twist = np.cross(lever,nlocal)
    tau = (twist*axis).sum(1)
    # Point contacts solve F0+F1=n and ((p1-p0) cross F1) = torque.
    # The free scalar k is a pair of equal and opposite gripping forces.
    tangential = np.cross(twist,axis)/size[:,None]
    F1 = tangential-2.30*axis
    forces = np.stack([nlocal-F1,F1],axis=1)
    normal = (forces*normals).sum(2)
    slip = np.linalg.norm(forces-normal[:,:,None]*normals,axis=2)-.4*normal
    score = 85.*np.abs(tau)+.60*slip.max(1)+.3*(1.-align)
    result = dict(q=q,R=R,X=X,rods=rods,width=width,normal_alignment=agreement,
                  contact=sec,score=score,slip=slip,torsion=tau,delta=delta,
                  neighbour=gaps,exit_margin=exit_margin,iterations=data[:,4])
    return {k:v[cut] for k,v in result.items()},info


def candidate(d,batch,index):
    b = {k:v[index] for k,v in batch.items()}
    q,R,X,rods = b['q'],b['R'],b['X'],b['rods']
    assert b['normal_alignment'].min()>=.70 and b['exit_margin']>0.
    pair = jaws(rods)
    P = pose(R,X)
    world = np.vstack([m['vertices'] for m,_ in pair])@R.T*d.W+X
    floor = ((world-d.cam['origin'])@d.n).min()/d.W
    assert floor>.0005
    collision = occlusion(world,d.cam['bg_depth'],d.K,d.W)
    Y = (d.cloud-X)@R/d.W
    dist = clearance(Y,rods).min(1)
    assert np.abs(dist).max()<1.e-6,dist
    info = dict(yaw=q[0],pitch=q[1],roll=q[2],plate_margin_W=float(floor),
                projected_depth_overlap=float(collision),normal_alignment=b['normal_alignment'].tolist(),
                side_contact_W=b['contact'].tolist(),min_gaps_W=dist.tolist(),
                axial_stagger_W=float(b['delta'][0]),cross_stagger_W=float(b['delta'][2]),
                shaft_exit_margin_px=float(b['exit_margin']),neighbour_W=b['neighbour'].tolist())
    return float(b['score']),P,float(b['width']),pair,info
