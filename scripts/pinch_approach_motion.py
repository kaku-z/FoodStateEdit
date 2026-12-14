"""Run native camera flight, contact, safety and control emission for a staggered pair."""
from pinch_approach import (argparse,perf_counter,DATA,OUT,np,save,read,sha,
                            prepare,previous,screen,candidate,evaluate,H,MU,BUDGET,STEP)
from force_balance import compressed
from force_motion import flight,finish
from pinch_approach_entry import bind
from com_margin import saved


def reconstruct(d,row):
    q = np.array(row['q'])
    batch,trace = screen(d,q[None],13)
    assert batch is not None, trace
    geometry = candidate(d,batch,0)
    check = evaluate(d,geometry)
    assert 'radius_W' in check and 'rejected' not in check
    for field in ('gap_W','beta','radius_W','pressure_angle','closing_clearance_W'):
        assert abs(row[field]-check[field])<1.e-9, (field,row[field],check[field])
    held,stats = compressed(d,geometry)
    assert held is not None and abs(stats['pressure_angle']-row['pressure_angle'])<1.e-10
    return geometry,held


def verify(folder,scene,x):
    cert = saved(DATA/'cross/inputs'/scene,folder,budget=BUDGET,h=H,mu=MU)
    original = read(folder/'com_margin.json')
    assert cert==original and cert['radius_W']>0. and cert['infeasible']==[]
    assert [f['frame'] for f in cert['frames']]==list(range(30,65))
    complete = read(folder/'complete.json')
    assert complete['control_sha256']==sha(folder/'control.npz')
    with np.load(folder/'control.npz') as ctrl:
        video = np.bitwise_xor.accumulate(ctrl['xor'],axis=0)
        labels = ctrl['labels']
    assert video.shape==(65,480,640,3) and video.dtype==np.uint8
    assert labels.shape==(65,480,640) and labels.dtype==np.uint8
    assert np.array_equal(video[0],x['photo']) and np.array_equal(labels[0],x['target'])
    assert np.all((labels[30:]==1).any((1,2))) and np.all((labels[30:]==2).any((1,2)))
    assert not labels[-1,x['target']].any()
    delta = np.abs(video[1:].astype(np.int16)-video[0]).mean()
    assert np.isfinite(delta) and delta>0. and delta==complete['mean_delta_l1']
    print('control delta_l1',delta,'transfer radius',cert['radius_W'],'peak mg',cert['peak_required_normal_mg'])
    save(folder/'verified.json',dict(frames=65,transfer_frames=35,delta_l1=delta,
         peak_required_normal_mg=cert['peak_required_normal_mg'],radius_W=cert['radius_W'],
         hashes={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}))


def run(scene,tag,parent,quota):
    folder,keys,x,d,distance = prepare(scene,tag)
    rows = previous(folder,keys,parent)
    eligible = [r for r in rows if 'radius_W' in r and r['radius_W']>0.]
    assert eligible
    source = OUT/parent/folder.name
    save(folder/'geometry_source.json',dict(parent=parent,quota=quota,
         sha256=sha(source/'ranked.json'),settings=read(source/'settings.json')))
    flights = folder/'flights'
    flights.mkdir()
    logs,ranked,rejected = [],[],[]
    for row in eligible[:quota]:
        geometry,held = reconstruct(d,row)
        plan,log = flight(d,distance,row,geometry,held,flights)
        logs.append(log)
        if plan is None:
            print('filtered',row['id'],log['rejected'])
            continue
        cert = plan[2]
        radius = cert['radius_W']
        print('flight',row['id'],'minimum beta',log['support_min'],'radius',radius,
              'peak mg',cert['peak_required_normal_mg'],'elapsed',perf_counter()-d.start)
        if radius is not None and radius>0.:
            ranked.append((radius,row,geometry,plan))
    save(folder/'flight_summary.json',logs)
    for radius,row,geometry,plan in sorted(ranked,key=lambda z:-z[0]):
        insertion,stats = bind(d,geometry,row,plan)
        if insertion is None:
            rejected.append(dict(id=row['id'],**stats))
            print('entry rejected',row['id'],stats)
            continue
        save(folder/'entry_rejections.json',rejected)
        finish(folder,keys,x,d,row,geometry,plan,insertion,stats)
        verify(folder,scene,x)
        return
    save(folder/'result.json',dict(status='rejected',successful_flights=len(ranked),
         entry_rejections=rejected,elapsed=perf_counter()-d.start))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=('potato','broccoli','pineapple'))
    parser.add_argument('tag')
    parser.add_argument('--parent',required=True)
    parser.add_argument('--quota',type=int,default=5)
    args = parser.parse_args()
    run(args.scene,args.tag,args.parent,args.quota)
