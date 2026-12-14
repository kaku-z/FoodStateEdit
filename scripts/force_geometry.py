"""Continuous 5-D chopstick entry geometry under the original camera and contact bounds."""
from itertools import product
from time import perf_counter
import numpy as np
from numba import njit
from scipy.stats import qmc
from foodstateedit.utensils.balanced_pinch import shell, closing, refine_jaws
from foodstateedit.utensils.pressure_contact import neighbour_points
from foodstateedit.utensils.shaft_obstacles import column_gap, plan_obstacles
from foodstateedit.utensils.equilibrium_pinch import OPENING
from foodstateedit.utensils.rolling_contact import solid_center
from foodstateedit.utensils.geometry import ChopsticksSpec
from foodstateedit.utensils.natural_motion import project

LIMIT = OPENING - .027
LOW = np.array([-52., 25., -12., -.055, .011])
HIGH = np.array([56., 61., 12., .055, .045])


def initial_grid(level):
    grid = np.array(list(product(np.arange(-52,60,4), np.arange(25,62,6),
                                 np.arange(-12,13,6), np.linspace(-.055,.055,12),
                                 np.linspace(.011,.045,9))))
    # Include angle boundaries in the continuous search as well as the original grid.
    q = qmc.Sobol(5, seed=613).random_base2(level)
    q[1::2,1:3] = np.clip((q[1::2,1:3] - .5) * 1.75 + .5, 0., 1.)
    return np.vstack([grid, LOW + q * (HIGH-LOW)])


def frames(n, q):
    # Vectorized projected_pickup.tool_axes followed by local X-roll.
    yaw, pitch, roll = np.deg2rad(q[:, :3]).T
    back = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros(len(q))])
    back -= (back @ n)[:, None] * n
    back /= np.linalg.norm(back, axis=1, keepdims=True)
    x = -np.cos(pitch)[:, None]*back - np.sin(pitch)[:, None]*n
    y = np.cross(n, x)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    z = np.cross(x, y)
    R = np.stack([x, np.cos(roll)[:, None]*y + np.sin(roll)[:, None]*z,
                     -np.sin(roll)[:, None]*y + np.cos(roll)[:, None]*z], axis=2)
    local = np.einsum('ni,nij->nj', -q[:, 3:4]*back + q[:, 4:5]*n, R)
    assert R.shape == (len(q),3,3) and np.allclose(np.linalg.det(R),1.)
    return R, local


@njit(cache=True)
def _contacts(raw, rotations, origin):
    """Discard only points outside both closing intervals before calling closing()."""
    data = np.zeros((len(rotations), 8))
    rows = np.empty_like(raw)
    for j in range(len(rotations)):
        R = rotations[j]
        x, z = origin[j,0], origin[j,2]
        count = 0
        for a,b,c in raw:
            px = a*R[0,0]+b*R[1,0]+c*R[2,0]
            dx = px-x
            if dx>.009:
                continue
            pz = a*R[0,2]+b*R[1,2]+c*R[2,2]
            u = max(0.,-dx/.9)
            if pz-z < -.009-.008*u or pz-z > .009+.028*u:
                continue
            rows[count,0] = px
            rows[count,1] = a*R[0,1]+b*R[1,1]+c*R[2,1]
            rows[count,2] = pz
            count += 1
        if count<2:
            continue
        i0, i1, middle, width = closing(rows[:count], x,z)
        if min(i0,i1)<0 or width<=.037:
            continue
        data[j,0] = width
        data[j,1] = middle
        data[j,2:5] = rows[i0]
        data[j,5:] = rows[i1]
    return data


def _rods(width):
    spec = ChopsticksSpec()
    a = width/2+spec.tip_radius
    rods = np.zeros((len(width),2,2,3))
    rods[:,0,0,1] = -a
    rods[:,1,0,1] = a
    rods[:,:,1,0] = -spec.length
    rods[:,0,1,1] = -spec.back_half_spacing
    rods[:,1,1,1] = spec.back_half_spacing
    rods[:,1,1,2] = spec.back_lift
    return rods


@njit(cache=True)
def _no_neighbours(Q, columns):
    keep = np.zeros(len(columns), np.bool_)
    for i in range(len(columns)):
        passes = True
        for j in range(2):
            a, b = columns[i,j]
            if column_gap(Q[::19],a,b)<.001 or column_gap(Q,a,b)<.001:
                passes = False
                break
        keep[i] = passes
    return keep


def _right_margin(K, rods):
    screen = project(rods.reshape(-1,3),K).reshape(-1,2,2,2)
    a,b = screen[:,:,0],screen[:,:,1]
    dx = b[:,:,0] - a[:,:,0]
    y = a[:,:,1] + (640.-a[:,:,0]) * (b[:,:,1]-a[:,:,1])/np.where(dx>0.,dx,1.)
    margin = np.minimum.reduce([b[:,:,0].min(1)-644, y.min(1)-22., 458.-y.max(1),
                                y[:,1]-y[:,0]-7.])
    return np.where(dx.min(1)>0.,margin,-np.inf)


def _normals(points, rods):
    d = rods[:,:,1]-rods[:,:,0]
    v = points-rods[:,:,0]
    u = np.clip((v*d).sum(2)/(d*d).sum(2),0.,1.)
    normal = v - u[:,:,None]*d
    normal /= np.linalg.norm(normal,axis=2,keepdims=True)
    return normal


class Domain:
    def __init__(self, cam, scene):
        self.cam, self.scene = cam, scene
        self.W, self.K, self.n = cam['W'],cam['K'],cam['axes'][:,2]
        self.center = solid_center(cam['food'])
        self.base = self.center-self.n*((self.center-cam['origin'])@self.n)
        self.cloud = shell(cam['food'],13)
        self.raw = {k:(shell(cam['food'],k)-self.base)/self.W for k in (2,9)}
        assert all(np.linalg.norm(z,axis=1).max()<.45 for z in self.raw.values())
        self.Q = neighbour_points(cam,scene)
        self.test = plan_obstacles(cam,scene)
        self.start = perf_counter()

    def screen(self, q):
        """Retain a pool satisfying the coarse grid rules and dense normal/exit limits."""
        assert q.ndim == 2 and q.shape[1] == 5 and len(q)>0
        assert np.all((q>=LOW-1.e-10)&(q<=HIGH+1.e-10))
        counts = dict(input=len(q))
        R,origin = frames(self.n,q)
        data = _contacts(self.raw[2],R,origin)
        width = data[:,0]
        origin[:,1] = data[:,1]
        points = data[:,2:].reshape(-1,2,3)
        dx = points[:,:,0]-origin[:,None,0]
        valid = (width>.037)&(width<LIMIT-.007)&(dx.min(1)>=-.052)&(dx.max(1)<=.004)
        idx = np.flatnonzero(valid)
        counts['section'] = len(idx)
        if not len(idx):
            return [],counts
        X = self.base+self.W*np.einsum('nij,nj->ni',R[idx],origin[idx])
        a,b = project(X,self.K),project(X-.05*R[idx,:,0],self.K)
        assert np.all((b[:,0]-a[:,0])>0.)
        crossing = a[:,1]+(640.-a[:,0])*(b[:,1]-a[:,1])/(b[:,0]-a[:,0])
        rods = _rods(width[idx])
        world = rods.reshape(len(idx),4,3) @ R[idx].transpose(0,2,1)
        centres = (X-self.cam['origin'])[:,None]/self.W+world[:,::2]
        valid = ((centres@self.n).min(1)>=.010)&(crossing>42)&(crossing<443)
        idx = idx[valid]
        counts['angle_floor'] = len(idx)
        if not len(idx):
            return [],counts
        # A slack prefilter on the approximate exits only. Exact cuts follow.
        tips3d = world[valid]*self.W+X[valid,None]
        keep = _right_margin(self.K,tips3d)>-15.
        idx = idx[keep]
        tips3d = tips3d[keep]
        counts['approx_exit'] = len(idx)
        columns = (tips3d-self.cam['origin'])@self.cam['axes']/self.W
        idx = idx[_no_neighbours(self.Q,columns.reshape(-1,2,2,3))]
        counts['coarse_safe'] = len(idx)
        if not len(idx):
            return [],counts
        # Match refine_jaws using the 9-step shell and the same closing rule.
        params = q[idx]
        R,origin = R[idx],origin[idx]
        data = _contacts(self.raw[9],R,origin)
        origin[:,1] = data[:,1]
        width = data[:,0]
        points = data[:,2:].reshape(-1,2,3)
        mask = (width>.037)&(width<LIMIT)&((points[:,:,0]-origin[:,None,0]).max(1)<=.004)
        ids = np.flatnonzero(mask)
        if not len(ids):
            return [],counts
        rods = _rods(width[ids])
        p = points[ids]
        direction = p[:,1]-p[:,0]
        direction /= np.linalg.norm(direction,axis=1,keepdims=True)
        normal = _normals(p-origin[ids,None],rods)
        align = ((normal[:,0]*direction).sum(1), -(normal[:,1]*direction).sum(1))
        valid = np.minimum(*align)>=.70
        X = self.base+self.W*np.einsum('nij,nj->ni',R[ids],origin[ids])
        mesh = rods.reshape(len(ids),4,3) @ R[ids].transpose(0,2,1)
        tips = mesh*self.W+X[:,None]
        valid &= _right_margin(self.K,tips)>0.
        counts['dense_normal_exit'] = int(valid.sum())
        if not valid.any():
            return [],counts
        cols = (tips-self.cam['origin']) @ self.cam['axes']/self.W
        valid[valid] = _no_neighbours(self.Q,cols[valid].reshape(-1,2,2,3))
        counts['dense_safe'] = int(valid.sum())
        if not valid.any():
            return [],counts
        # Necessary point-contact torsion and a preference for two upward-facing normals.
        nlocal = self.n @ R[ids]
        C = (self.center-self.base)/self.W @ R[ids]
        torque = np.abs((direction*np.cross(C-p[:,0],nlocal)).sum(1))
        support = np.minimum(align[0],align[1])
        elevation = (np.mean(normal,axis=1)*nlocal).sum(1)
        lever = np.linalg.norm(np.cross(C-p[:,0],direction),axis=1)
        score = 110.*torque + 12.*lever + 1.1*(1.-support) - .65*elevation
        return [(float(score[j]), params[i], R[i], origin[i], float(width[i]))
                for j,i in enumerate(ids) if valid[j]], counts

    def refine(self, seeds):
        assert seeds
        candidates = [(cost,R,origin,width,*q[:3]) for cost,q,R,origin,width in seeds]
        # Keep the original full mesh floor, shaft alignment and projection checks.
        exact = refine_jaws(self.cam,self.base,candidates,len(seeds),LIMIT,pose_indices=slice(15,16))
        # Recover the two translation parameters analytically from the re-centred pose.
        result = []
        for cost,P,width,pair,stats in exact:
            R = P[:3,:3]
            pos = R.T @ (P[:3,3]-self.base)/self.W
            back = R[:,0]-(R[:,0]@self.n)*self.n
            back /= np.linalg.norm(back)
            mat = (np.stack([back,self.n])@R)[:,[0,2]]
            a,h = np.linalg.solve(mat.T,pos[[0,2]])
            q = np.array([stats['yaw'],stats['pitch'],stats['roll'],a,h])
            assert np.all((q>=LOW-1.e-9)&(q<=HIGH+1.e-9))
            result.append((q,(cost,P,width,pair,stats)))
        return result

