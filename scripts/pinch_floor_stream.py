"""Budget the same sorted terminal search, saving one shortlist per verified grip."""
from itertools import islice
from pinch_floor import np,save,prepare,argparse,footprint,perf_counter,apply
from pinch_floor_endpoints import source,recover,terminal,options,visual


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    rows = source(d,keys,a.source,folder)
    ref = visual(d,np.eye(4),None,None)
    ends = []
    for row in rows[:a.count]:
        geom,held,data,patches,G,c,evidence = recover(d,row)
        if evidence['minimum']<=0.:
            continue
        ns = np.stack([n.mean(0)/np.linalg.norm(n.mean(0)) for p,n in patches])
        scores = []
        ranked = options(d,data,distance,patches)
        for i,(X,R,record) in enumerate(islice(ranked,a.limit)):
            state,angle = terminal(d,held,data,X,R)
            gap,area = footprint(d,state,c)
            if gap.min()<=0.:
                continue
            shape = visual(d,state[2],state[0],state[1])[:4]/ref[:4]
            rays = apply(state[1],c)
            rays /= np.linalg.norm(rays,axis=1,keepdims=True)
            dot = (ns*(rays@state[1][:3,:3])).sum(1)
            scores.append(dict(id=row['id'],record=record,angle=angle,margin_px=gap.tolist(),
                               area_px2=area[:,:3].tolist(),shape=shape.tolist(),
                               X=X.tolist(),R=R.tolist(),dot=dot.tolist()))
        print('grip',row['id'],'examined',i+1,'candidate pool size',record['feasible_hull'],
              'positive',len(scores),'shape pass',sum(v['shape'][0]>=.60 for v in scores),
              'elapsed',perf_counter()-d.start)
        save(folder/(row['id']+'.json'),scores)
        ends.extend(scores)
    save(folder/'terminal.json',ends)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--limit',type=int,default=384)
    run(p.parse_args())
