"""Full dynamics, geometric, visibility and original contact checks on ray trajectories."""
from pinch_floor import (np,OUT,OLD,save,read,sha,prepare,argparse,perf_counter,_beta,apply,
                         BUDGET,MU,H)
from pinch_floor_endpoints import source,recover
from pinch_floor_ray import Flight,poses,contact_demand
from pinch_floor_paths import smooth
from pinch_floor_screen import full
from pinch_floor_metrics import metric,saved_states,reference_paths
from pinch_approach_entry import bind
from pinch_approach_motion import verify
from force_motion import finish
from hashlib import sha256


def measure(d,data,G,trial):
    f = Flight(d,data,trial['endpoint'])
    path = f.bind(trial['controls'])
    states,tool,P,M = poses(path)
    _,demand,_ = contact_demand(d.cam,tool,P,M,.25,thin=13)
    # Prioritise the highest accelerations, before solving all eight corners.
    order = np.argsort(-np.linalg.norm(demand[:,:3],axis=1))
    for i in order[:8]:
        b = demand[i]
        beta = _beta(G,b)
        if beta<=1./BUDGET:
            return None,dict(rejected='budget',frame=int(i+30),beta=beta,demand=b.tolist())
    check = full(d,data,path)
    if 'rejected' in check:
        return None,check
    m = check['measure']
    cert = check['certificate']
    signal = np.array(m['visible_contact']['clearance_px'])
    indices = np.array(trial['frame_samples'])-30
    assert np.array_equal(signal[indices],np.array(trial['margin_px']))
    assert m['transition']['bilateral_positive']==4
    if min(m['all']['side_positive'])<=17 or m['terminal']['bilateral_positive']<11:
        return None,dict(check,rejected='insufficient_contact')
    score = (m['all']['bilateral_positive']+m['initial']['bilateral_positive']*.5
             +.85*min(4.,float(signal[15:].min()))+.25*m['transition']['min_margin']
             +.85*float(np.minimum(4.,signal[15:].min(1)).mean())
             +1.5*m['all']['weaker_min_length']+.8*m['all']['lower_quartile']
             +1.8*m['all']['min_photo_area']+125.*cert['radius_W']-.35*cert['peak_required_normal_mg']
             -.010*trial['jerk']-.8*trial['endpoint']['record']['cost']
             -.45*trial['peak_speed'])
    return path,dict(check,score=float(score))


def compare(group,folder,keys,x):
    after = saved_states(folder,keys)
    with np.load(folder/'control.npz') as c:
        clip = np.bitwise_xor.accumulate(c['xor'],axis=0)
        labels = c['labels']
    assert np.array_equal(clip[0],x['photo']) and np.array_equal(labels[0],x['target'])
    record = {}
    for code,old in reference_paths(group,folder.name).items():
        assert len(saved_states(old,keys,group))==35
        with np.load(old/'control.npz') as c:
            video = np.bitwise_xor.accumulate(c['xor'],axis=0)
            assert np.array_equal(c['labels'][0],x['target']) and np.array_equal(video[0],clip[0])
        delta = np.abs(clip.astype(np.int16)-video)
        change = delta.mean((1,2,3))
        active = np.flatnonzero(change>0.)
        assert np.isfinite(change).all() and change[0]==0. and np.all(change[31:]>0.)
        record[code] = dict(parent_sha256=sha(old/'control.npz'),frame0_equal=True,target0_equal=True,
             mean_delta_l1=float(delta.mean()),transfer_delta_l1=float(delta[30:].mean()),
             frame_delta_l1=change.tolist(),active_frames=active.tolist(),
             changed_rgb_pixels=int((delta>0.).any(3).sum()))
        print('against',code,'active',active.tolist(),'delta_l1',delta.mean(),'transfer',delta[30:].mean())
    save(folder/'changes.json',dict(inputs=keys,photo_sha256=sha256(x['photo'].tobytes()).hexdigest(),
         target_sha256=sha256(x['target'].tobytes()).hexdigest(),control_sha256=sha(folder/'control.npz'),
         transfer_frames=len(after),comparisons=record))


def emit(folder,keys,x,d,trial,row,context,path,check,group):
    geometry,held,data,patches,G,c,evidence = context
    cert = check['certificate']
    actual = check['measure']['visible_contact']
    clock_time,amount,h,slide,twist = trial['controls'][:5]
    assert amount<0. and slide<=h/trial['endpoint']['record']['height']-smooth(1./3.)-.015
    assert trial['jerk']<=500. and trial['peak_speed']<=1.7
    rec = dict(trial['endpoint']['record'],control_law='transported_camera_ray',
               minimum_view_fraction=-amount,clock_at_frame=30.+clock_time,controls=trial['controls'],
               waypoint_time=10./24.,waypoint_height=trial['controls'][2],
               jerk=trial['jerk'],peak_rotation_rate=trial['peak_speed'],
               rotation_deg=trial['endpoint']['angle'],source_frame=30,last_moving_frame=60,
               minimum_exit_gap_px=check['minimum_exit_gap_px'],ray_angle_deg=trial['view_angle_deg'],
               visible_summary=check['measure']['all'])
    plan = path,rec,cert,evidence,actual
    insertion,stats = bind(d,geometry,row,plan)
    if insertion is None:
        return stats
    save(folder/'selected.json',dict(trial=trial,static=row,checks=check))
    finish(folder,keys,x,d,row,geometry,plan,insertion,stats)
    verify(folder,folder.name.removesuffix('_chopsticks'),x)
    states = saved_states(folder,keys)
    assert metric(d,states)==check['measure']
    compare(group,folder,keys,x)
    return dict(status='accepted')


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    assert a.routes.isidentifier()
    src = OUT/a.routes/folder.name
    meta = read(src/'settings.json')
    assert meta['inputs']==keys
    rows = source(d,keys,meta['parameters']['source'],folder)
    plans = read(src/'proposals.json')
    assert plans
    audit = folder/'checks'
    audit.mkdir()
    cache = {}
    selected = []
    tried = []
    def allowed(t):
        _,r,h,b,_ = t['controls'][:5]
        return (r<0. and b<=h/t['endpoint']['record']['height']-smooth(1./3.)-.015
                and t['jerk']<=500. and t['peak_speed']<=1.7)
    def priority(t):
        if a.smooth:
            return (t['merit']-.5*t['endpoint']['record']['cost']-.004*t['jerk']
                    -.45*t['peak_speed']+2.*t['shape_min'][0])
        return t['merit']-a.penalty*np.log1p(t['jerk']/160.)
    assert not a.emit or a.smooth
    ranking = sorted([(i,t) for i,t in enumerate(plans) if not a.smooth or allowed(t)],
                     key=lambda r:-priority(r[1]))
    for i,trial in ranking[:a.limit]:
        key = trial['id']
        row, = [r for r in rows if r['id']==key]
        if key not in cache:
            cache[key] = recover(d,row)
        context = cache[key]
        assert context[-1]['minimum']>0.
        path,check = measure(d,context[2],context[4],trial)
        save(audit/f'route_{i}.json',dict(trial=trial,checks=check))
        brief = dict(index=i,id=key,endpoint=trial['endpoint']['record']['endpoint_id'],
                     controls=trial['controls'],jerk=trial['jerk'])
        if path is None:
            brief['rejected'] = check['rejected']
            if 'beta' in check:
                brief.update(frame=check['frame'],beta=check['beta'])
        else:
            cert,m = check['certificate'],check['measure']
            brief.update(score=check['score'],peak=cert['peak_required_normal_mg'],radius_W=cert['radius_W'],
                         all=m['all'],early=m['initial'],middle=m['transition'])
            selected.append((check['score'],trial,row,context,path,check))
        tried.append(brief)
        print(brief,'elapsed',perf_counter()-d.start)
        if len(selected)==a.quota:
            break
    save(folder/'summary.json',dict(routes=a.routes,sha256=sha(src/'proposals.json'),trials=tried))
    if a.emit:
        for score,trial,row,context,path,check in sorted(selected,key=lambda v:-v[0]):
            result = emit(folder,keys,x,d,trial,row,context,path,check,a.reference)
            if 'rejected' in result:
                print('entry rejected',result)
            else:
                assert result['status']=='accepted'
                return
        save(folder/'rejection.json',dict(status='rejected',reason='no_candidate_passed'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('routes')
    p.add_argument('--limit',type=int,default=22)
    p.add_argument('--quota',type=int,default=5)
    p.add_argument('--penalty',type=float,default=.65)
    p.add_argument('--emit',action='store_true')
    p.add_argument('--smooth',action='store_true')
    p.add_argument('--reference',choices=('approach','force'),default='approach')
    run(p.parse_args())
