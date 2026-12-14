"""Lift the bound fork and food along the viewing ray before lateral withdrawal."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,read,apply,project,withdraw,
                           audit_camera,exposures,validate,image_sample)
from entry_probe import changed_grasp
from entry_choices import MARGIN,smooth,minimum_margin,unit,pose
from entry_volume import info
from foodstateedit.utensils.wrist_lift import acquired,lift_basis
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull


class ClearLift:
    """Retain the joint endpoint, the clamped rise, the link and the endpoint spin."""
    def __init__(self,cam,original,record):
        self.cam,self.path,self.record = cam,original,record
        P,M,X0,A,B,H,g,steel = acquired(cam,*original(15.))
        P1 = original(30.)[1]
        W,n = cam['W'],cam['axes'][:,2]
        initial,R1 = P[:3,:3],P1[:3,:3]
        X1 = P1[:3,3]/W+R1@A
        height = (X1-X0)@n
        assert abs(height-record['height'])<1.e-11
        self.up = height*n
        self.side = X1-X0-self.up
        # A small positive motion along this plate-plane vector, together with
        # the rise, initially follows the camera ray rather than the plate normal.
        self.toward = height*(X0/(X0@n)-n)
        assert abs(self.toward@n)<1.e-12
        self.probes = np.vstack([H,B[ConvexHull(B).vertices]])
        self.height,self.W,self.n = height,W,n
        self.initial,self.X0,self.A,self.g,self.steel = initial,X0,A,g,steel
        self.spin = Rotation.from_matrix(R1@initial.T).as_rotvec()
        self.link = np.linalg.solve(P,M)
        self.uv0 = project(X0,cam['K'])
        self.along = unit(project(X1,cam['K'])-self.uv0)
        self.radius = np.sqrt(cam['target'].sum()/np.pi)

    def trial(self,clearance,lag,detour):
        cam,record = self.cam,self.record
        _,b,c = record['offsets']
        a = clearance/self.height-smooth(1/3)
        bend = self.toward*detour
        def phases(u):
            z = np.clip((u-lag)/(1.-lag),0.,1.)
            k = lift_basis(z)
            return smooth(u)+a*lift_basis(u),smooth(z)+b*k,smooth(z)+c*k
        def points(u):
            rise,travel,turn = phases(u)
            X = self.X0+np.outer(rise,self.up+bend)+np.outer(travel,self.side-bend)
            R = Rotation.from_rotvec(np.outer(turn,self.spin)).as_matrix()@self.initial
            return X,R
        def sample(t):
            if t<15.:
                return self.path(t)
            assert t<=32.
            u = np.clip((2*t-30.)/30.,0.,1.)
            X,R = points(u)
            P = pose(R[0],self.W*(X[0]-R[0]@self.A))
            return self.steel,P,P@self.link
        grid = np.linspace(0,1,61)
        rise,travel,turn = phases(grid)
        assert abs(rise[20]*self.height-clearance)<1.e-10
        assert min(np.min(np.diff(a)) for a in (rise,travel,turn))>=-1.e-9
        assert (rise>=travel-1.e-10).all()
        X,R = points(grid)
        for t in (15.,30.,32.):
            before,after = self.path(t),sample(t)
            assert max(np.max(abs(before[k]-after[k])) for k in (1,2))<1.e-11
        screen = project(X,cam['K'])
        step = np.min(np.diff(screen,axis=0)@self.along)
        displacement = np.linalg.norm(screen[20]-self.uv0)/self.radius
        raised = self.probes@R.transpose(0,2,1)+X[:,None]
        margin = np.min(minimum_margin(project(raised,cam['K']),640,480))
        plate = ((raised-cam['origin']/self.W)@self.n).min()
        def jerk(v):
            return np.mean(np.sum((np.diff(v,3,axis=0)*60**3)**2,axis=1))
        energy = jerk(X+R@self.g)+.5*jerk(X)+.06*jerk(np.outer(turn,self.spin))
        cost = energy/400.+(displacement-1.)**2+.5*((c+.04)/.08)**2
        meta = dict(cost=float(cost),jerk=float(energy),offsets=[float(a),b,c],
                    waypoint_height=float(clearance),progress_radii=float(displacement),
                    delay_fraction=float(lag),camera_fraction=float(detour),minimum_step_px=float(step),
                    minimum_plate_W=float(plate),minimum_margin_px=float(margin))
        return sample,meta


def metrics(field,motion,times):
    gap = []
    observations = []
    for t in times:
        mesh,P,M = motion(t)
        test = field.test(mesh,P,'depth')
        if test['gap_W'] is not None:
            gap.append((test['gap_W'],float(t)))
        r = info(field,M)
        observations.append(dict(t12=float(t),**r))
    least = min((r['gap'],r['t12']) for r in observations if r['gap'] is not None)
    return dict(steel=min(gap),points=least,total_inside=sum(r['inside'] for r in observations),
                peak_inside=max(r['inside'] for r in observations))


def trialset(cam,field,original,record,out):
    planner = ClearLift(cam,original,record)
    checkpoints = np.linspace(15.,30.,31)
    baseline = metrics(field,original,checkpoints)
    rows = []
    print('baseline',baseline,flush=True)
    for lag in (0.,.06,.12,.18,.24,.30,.36,.42):
        for detour in (0.,.35,.55,.75,.9,1.):
            for clearance in (.10,.11,.12):
                motion,meta = planner.trial(clearance,lag,detour)
                if meta['minimum_step_px']<-.02 or meta['minimum_margin_px']<17. or meta['minimum_plate_W']<-1e-7:
                    rows.append(dict(**meta,veto='camera or plate'))
                    continue
                tests = metrics(field,motion,checkpoints)
                rows.append(dict(**meta,veto='steel' if tests['steel'][0]<MARGIN else None,**tests))
        keep = [r for r in rows if r['veto'] is None]
        print('lag',lag,'passing',len(keep),'of',len(rows),flush=True)
    save(out/'search.json',dict(original=baseline,attempts=rows))
    assert keep
    for r in sorted(keep,key=lambda k:(k['total_inside'],k['cost']))[:3]:
        print('near minimum',r,flush=True)


def probe(src,out):
    keys,x,s,cam,engage,field = changed_grasp(src,out)
    distance = cv2.resize(x['distance'],(640,480))*5/3
    original,record = withdraw(cam,engage,distance)
    save(out/'withdraw.json',record)
    trialset(cam,field,original,record,out)


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isalnum() for arg in sys.argv[1:])
    probe(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'))
