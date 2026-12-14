"""Control viewing direction in the moving hand, separating it from roll about the image ray."""
import json
from pinch_floor import (np,OUT,save,read,sha,prepare,argparse,footprint,perf_counter,
                         project,_beta)
from pinch_floor_endpoints import source,recover,Rotation
from pinch_floor_paths import smooth,minimum_margin
from pinch_floor_metrics import visual
from pinch_approach_geometry import _obstacles
from foodstateedit.utensils.wrist_lift import lift_basis
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.support_wrench import contact_demand
from force_geometry import _right_margin
from force_motion import poses
from scipy.spatial import ConvexHull
from pinch_floor_clock import clock_spline


def unit(x):
    n = np.linalg.norm(x,axis=-1,keepdims=True)
    assert n.min()>0.
    return x/n


def transport(x,y):
    """Short geodesic taking a unit vector x to y."""
    v = np.cross(x,y)
    c = (x*y).sum(-1)
    assert c.min()>0.
    s = np.linalg.norm(v,axis=-1)
    return v/np.sinc(np.arctan2(s,c)[...,None]/np.pi)


def clock(t,duration,ramp):
    """Integral of a cosine-ramped velocity, with two stationary ends."""
    z = np.clip(t/duration,0.,1.)
    a = np.minimum(z,1.-z)
    h = np.minimum(a,ramp)
    b = .5*(h-ramp/np.pi*np.sin(h*np.pi/ramp))+a-h
    return np.where(z<.5,b/(1.-ramp),1.-b/(1.-ramp))


class Flight:
    def __init__(self,d,data,endpoint):
        P,M,self.X0,self.A,self.B,self.head,self.g,self.mesh = data
        self.work = np.vstack([self.B[ConvexHull(self.B).vertices],self.head])
        self.W,self.n,self.K = d.W,d.n,d.K
        self.R0,self.link = P[:3,:3],np.linalg.solve(P,M)
        self.X1 = np.array(endpoint['X'])
        self.R1 = np.array(endpoint['R'])
        self.height = float((self.X1-self.X0)@d.n)
        self.slide = self.X1-self.X0-self.height*d.n
        self.v0,v1 = unit(self.X0),unit(self.X1)
        u0,u1 = self.v0@self.R0,v1@self.R1
        self.u0 = u0
        self.shift = transport(u0,u1)
        self.arc = float(np.linalg.norm(self.shift))
        base = (Rotation.from_rotvec(transport(self.v0,v1)).as_matrix()@self.R0@
                Rotation.from_rotvec(-self.shift).as_matrix())
        difference = Rotation.from_matrix(self.R1@base.T).as_rotvec()
        self.twist = float(v1@difference)
        assert np.linalg.norm(difference-self.twist*v1)<1.e-9
        self.screen_goal = unit(project(self.X1,self.K)-project(self.X0,self.K))
        self.endpoint = endpoint

    def evaluate(self,times,controls):
        T,ramp,H,b,lead = controls[:5]
        frames = np.clip(2.*times-30.,0.,30.)
        u = frames/30.
        phase = smooth(u)
        if ramp<0.:
            view = clock_spline(T,-ramp)(frames)
            rise = self.height*phase+(H-self.height*smooth(1./3.))*lift_basis(u)
        else:
            view = clock(frames,T,ramp)
            beta = (H-self.height*smooth(1./3.))/(clock(10.,T,ramp)-smooth(1./3.))
            assert 0.<beta<self.height
            rise = (self.height-beta)*phase+beta*view
        slide = phase+b*lift_basis(u)
        X = self.X0+rise[:,None]*self.n+slide[:,None]*self.slide
        ray = unit(X)
        co = Rotation.from_rotvec(transport(self.v0,ray)).as_matrix()
        if len(controls)==7:
            assert ramp<0.
            k,h = controls[5:]
            advance = k*self.shift+h*np.cross(self.u0,self.shift)
            swing = phase[:,None]*self.shift+(view-phase)[:,None]*advance
            spin = self.twist*phase+lead*(view-phase)
        else:
            assert len(controls)==5
            swing = view[:,None]*self.shift
            spin = self.twist*((1.-lead)*phase+lead*view)
        relative = Rotation.from_rotvec(-swing).as_matrix()
        roll = Rotation.from_rotvec(spin[:,None]*ray).as_matrix()
        R = roll@co@self.R0@relative
        P = np.repeat(np.eye(4)[None],len(u),axis=0)
        P[:,:3,:3] = R
        P[:,:3,3] = self.W*(X-R@self.A)
        return X,R,P,P@self.link

    def bind(self,controls):
        def path(t):
            assert 15.<=t<=32.
            X,R,P,M = self.evaluate(np.array([t]),controls)
            return self.mesh,P[0],M[0]
        return path


def preview(d,f,c,controls,ref,held):
    t = np.linspace(15.,30.,61)
    X,R,P,M = f.evaluate(t,controls)
    assert np.allclose(P[0],held[1]) and np.allclose(M[0],held[2])
    assert np.allclose(R[-1],f.R1) and np.allclose(X[-1],f.X1)
    assert abs((X[20]-X[0])@f.n-controls[2])<1.e-10
    screen = project(X,f.K)
    if (np.diff(X,axis=0)@d.n).min()<-1.e-9:
        return None,'vertical_reversal'
    if (np.diff(screen,axis=0)@f.screen_goal).min()<-.02:
        return None,'centroid_reversal'
    wrist = X+R@f.g
    if np.linalg.norm(wrist-wrist[0],axis=1).max()>=.53:
        return None,'reach'
    speed = Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).magnitude()*48.
    if speed.max()>1.9:
        return None,'speed'
    work = f.work@R.transpose(0,2,1)+X[:,None]
    if ((work-d.cam['origin']/f.W)@d.n).min()<-1.e-7:
        return None,'floor'
    if minimum_margin(project(work,f.K),640,480).min()<17.:
        return None,'frustum'
    rods = axes(f.mesh,f.W)
    pos = rods.reshape(4,3)@R.transpose(0,2,1)+P[:,None,:3,3]/f.W
    if pos[:,:,2].min()<=.05 or _right_margin(f.K,pos).min()<=0.:
        return None,'right_exit'
    plate = ((pos[::3]-d.cam['origin']/f.W)@d.cam['axes']).reshape(-1,2,2,3)
    if _obstacles(d.Q,plate).min()<=0.:
        return None,'air'
    shape = np.array([visual(d,M[i],f.mesh,P[i])[:4]/ref[:4] for i in (16,24,36,48)])
    if shape[:,0].min()<.60 or shape[:,2].min()<.85 or shape[:,3].min()<.75:
        return None,'photo'
    indices = [6,7,8,9,10,11,12,13,14,15,16,17,18,21,24,27,30]
    vis = [footprint(d,(f.mesh,P[2*i],M[2*i]),c) for i in indices]
    margin = np.array([v[0] for v in vis])
    raw = np.array([v[1][:,1] for v in vis])
    weakest = margin.min(1)
    if (weakest[9:13]<=0.).any():
        return None,'middle'
    def jerk(v):
        return float(np.mean(np.sum((np.diff(v,n=3,axis=0)*60.**3)**2,axis=1)))
    rotation = Rotation.from_matrix(R@f.R0.T).as_rotvec()
    energy = jerk(wrist)+.5*jerk(X)+.06*jerk(rotation)
    merit = (float((weakest>0.).sum())+.9*min(2.,float(weakest[9:13].min()))
             +.30*float(weakest[9:].mean())+.8*float(np.min(shape[:,0]))
             +.015*min(15.,float(raw[9:13].min()))-.15*f.endpoint['record']['cost']
             -.2*float(speed.max())-.13*np.log1p(energy/120.))
    return dict(merit=float(merit),peak_speed=float(speed.max()),jerk=energy,
        shape_min=shape.min(0).tolist(),controls=controls,margin_px=margin.tolist(),
        frame_samples=[30+i for i in indices],view_angle_deg=float(np.rad2deg(f.arc)),
        twist_deg=float(np.rad2deg(f.twist))),None


def selection(d,data,G,ends,count):
    options = []
    for e in ends:
        shape = e['shape']
        if shape[0]<.60 or shape[2]<.85 or shape[3]<.75:
            continue
        f = Flight(d,data,e)
        # Prefer a short change in viewing direction and a stable endpoint
        # on both sides. This is a priority only, never a relaxed constraint.
        score = (min(min(e['margin_px']),2.)+.7*min(shape[0],.8)-1.45*f.arc
                 -.23*e['record']['cost']-.13*abs(f.twist))
        options.append((score,f))
    chosen = []
    for score,f in sorted(options,key=lambda a:-a[0]):
        if _beta(G,np.r_[d.n@f.R1,np.zeros(3)])<=.2:
            continue
        chosen.append(f)
        if len(chosen)==count:
            break
    return chosen


def sweep(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    assert a.endpoints.isidentifier()
    src = OUT/a.endpoints/folder.name
    conf = read(src/'settings.json')
    assert conf['inputs']==keys and conf['parameters']['source']==a.source
    ends = read(src/'terminal.json')
    rows = source(d,keys,a.source,folder)
    ref = visual(d,np.eye(4),None,None)
    records = []
    stats = {}
    with (folder/'scanned.jsonl').open('x',encoding='utf-8') as log:
        for row in rows[:conf['parameters']['count']]:
            geometry,held,data,patches,G,c,evidence = recover(d,row)
            if evidence['minimum']<=0.:
                continue
            pool = selection(d,data,G,[e for e in ends if e['id']==row['id']],a.count)
            for i,f in enumerate(pool):
                clocks = (11.,12.,13.,14.,15.,16.) if a.smooth else (8.,10.,12.,14.)
                poses = (((-.88,.075,-.035,0.),(-.88,.09,.01,0.),(-.88,.10,-.05,.1))
                         if a.smooth else ((.24,.105,-.050,.15),(.30,.115,.010,0.),
                                           (.27,.090,.010,0.),(.22,.115,-.065,.0)))
                for T in clocks:
                    for ramp,H,b,lead in poses:
                        trial,fail = preview(d,f,c,[T,ramp,H,b,lead],ref,held)
                        if fail is not None:
                            stats[fail] = stats.get(fail,0)+1
                            continue
                        report = dict(id=row['id'],endpoint=f.endpoint,**trial)
                        records.append(report)
                        print(json.dumps(report,allow_nan=False),file=log,flush=True)
                if i%8==0:
                    print('ray',i+1,'eligible',len(records),'reject',stats,'elapsed',perf_counter()-d.start)
    records.sort(key=lambda r:-r['merit'])
    save(folder/'proposals.json',records)
    save(folder/'summary.json',dict(passed=len(records),reasons=stats,elapsed_s=perf_counter()-d.start))
    for r in records[:4]:
        print('leading',r['endpoint']['record']['endpoint_id'],r['merit'],r['controls'],
              np.round(r['shape_min'],3),r['peak_speed'],r['jerk'],np.min(r['margin_px'],axis=1))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','pineapple','broccoli'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('endpoints')
    p.add_argument('--count',type=int,default=48)
    p.add_argument('--smooth',action='store_true')
    sweep(p.parse_args())
