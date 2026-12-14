"""Score compressed grasp geometry before the verified camera-space transfer."""
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from foodstateedit.utensils.equilibrium_pinch import PRESS, OPENING, interface
from foodstateedit.utensils.pressure_contact import contact_law, gap
from foodstateedit.utensils.shaft_obstacles import closing_clearance
from foodstateedit.utensils.geometry import merge
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.natural_motion import apply
from foodstateedit.utensils.support_wrench import shafts, force_cone
from com_margin import _ray, SCALE, box_margin

BUDGET = 5.
H = .0005
MU = .4


@njit(cache=True)
def _near(points, rods):
    """Exact narrow phase for the tapered rods, with slack before shafts()."""
    mask = np.zeros(len(points),np.bool_)
    for rod in rods:
        a = rod[0]
        b = rod[1]-a
        n = b@b
        for i in range(len(points)):
            x = points[i,0]-a[0]
            y = points[i,1]-a[1]
            z = points[i,2]-a[2]
            t = min(1.,max(0.,(x*b[0]+y*b[1]+z*b[2])/n))
            if (x-t*b[0])**2+(y-t*b[1])**2+(z-t*b[2])**2 < (.009+.008*t+.001)**2:
                mask[i] = True
    return points[mask]


def _beta(G,b):
    return _ray(G,np.c_[G.T*SCALE,-np.ones(G.shape[1])],np.zeros(6),b,1.)[0]


def _torsion(center, patches, G, b):
    # A necessary bound along the line through the two mean contact points.
    x,y = [p.mean(0) for p,n in patches]
    a = y-x
    a /= np.linalg.norm(a)
    axis = np.r_[np.cross(a,center-x),a]
    nominal = axis@b
    shift = np.abs(np.cross(b[:3],a)).sum()
    assert shift>1.e-6
    z = axis@G
    return float(min(BUDGET*max(z.max(),0.)-nominal,nominal-BUDGET*min(z.min(),0.))/shift)


def compressed(d, candidate):
    cost,P,width,pair,stats = candidate
    mesh = merge(pair[0][0],pair[1][0])
    mesh['vertices'] *= d.W
    rods = axes(mesh,d.W)
    Y = apply(np.linalg.inv(P),d.cloud)/d.W
    delta = [gap(Y,r,np.zeros(3)) for r in rods]
    if np.max(np.abs(delta))>=H:
        return None,dict(rejected='dense_gap',gap_W=delta)
    if d.test(P,rods).min()<.001:
        return None,dict(rejected='neighbour_at_touch')
    solve, closed, *_ = contact_law(d.cam,mesh,P,d.cloud)
    root = solve(PRESS)
    if 'reason' in root:
        return None,dict(rejected=root['reason'],gap_W=float(root['gap']))
    theta,dx = root['angle'],root['shift']
    grasp = closed(-theta,PRESS,dx)
    if d.test(P,axes(grasp[0],d.W)).min()<.001:
        return None,dict(rejected='neighbour_at_pressure')
    return grasp,dict(pressure_angle=float(theta),gap_W=float(width),
                      projected_fraction=1.-stats['projected_depth_overlap'])


def cone_for_grasp(d, grasp):
    tool,P,M = grasp
    L = np.linalg.solve(P,M)
    C = apply(L,d.center)/d.W
    Y = apply(L,d.cloud)/d.W
    pts = _near(Y,axes(tool,d.W))
    patches = shafts(pts,tool,d.W,H)
    G = force_cone(patches,C,MU,count=12)
    return C,patches,G


def pressure_clear(d,candidate,theta):
    _,P,width,pair,_ = candidate
    opening = min(.062,OPENING-width)
    return float(closing_clearance(d.test,P,pair,opening,theta))


def evaluate(d, candidate):
    grasp,row = compressed(d,candidate)
    if grasp is None:
        return row
    C,patches,G = cone_for_grasp(d,grasp)
    b = np.r_[grasp[1][:3,:3].T@d.n, np.zeros(3)]
    beta = _beta(G,b)
    torsion = _torsion(C,patches,G,b)
    row.update(beta=beta, torsion_bound_W=torsion, contact_samples=[len(p) for p,n in patches])
    if beta*BUDGET < 1.:
        # Elastic residuals provide a continuous ranking even outside the contact cone.
        # These virtual directions are never included in a feasibility certificate.
        d6 = np.eye(6)/SCALE/50.
        guide = _beta(np.hstack([G,d6,-d6]),b)
        row.update(relaxed_guide=guide,score=.7*beta+.3*guide)
        return row
    cert = box_margin(G,b,BUDGET)
    assert cert['radius_W'] is not None and cert['radius_W']<=torsion+1.e-7
    visible = interface(d.cam,[grasp])
    clearance = pressure_clear(d,candidate,row['pressure_angle'])
    r = cert['radius_W']
    evidence = visible['minimum']
    row.update(radius_W=r,visible_at_pressure=evidence,closing_clearance_W=clearance)
    if clearance<.001:
        row['rejected']='neighbour_during_press'
    elif evidence<=0. or row['projected_fraction']<=0.:
        row['rejected']='hidden_contact'
    else:
        row['score']=1.+250.*r+.35*(beta-.2)+.22*visible['factor']+.10*row['projected_fraction']
    return row

