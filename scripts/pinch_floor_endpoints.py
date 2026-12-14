"""Inspect contact and photo-face preservation jointly in the original endpoint workspace."""
from pinch_floor import (np,OUT,OLD,save,read,sha,prepare,argparse,screen,candidate,compressed,
                         cone_for_grasp,_beta,centers,footprint,perf_counter,apply)
from pinch_floor_metrics import visual
from pinch_approach_view import options,acquired,arcs
from foodstateedit.utensils.projected_pickup import pose
from foodstateedit.utensils.equilibrium_pinch import interface
from foodstateedit.utensils.continuous_carry import carry
from scipy.spatial.transform import Rotation


def source(d,keys,name,folder):
    assert name.isidentifier()
    if name.startswith('motion_'):
        src = OLD/name/folder.name
        assert read(src/'request.json')['input_sha256']==keys
        data = read(src/'engage.json')['selection']['pressure']
        assert sha(src/'engage.json')==read(src/'verified.json')['hashes']['engage.json']
        rows = [data]
    else:
        src = OUT/name/folder.name
        assert read(src/'settings.json')['inputs']==keys
        rows = [r for r in read(src/'ranked.json') if 'radius_W' in r]
    assert rows
    return rows


def recover(d,row):
    a,trace = screen(d,np.array(row['q'])[None],13)
    assert a is not None,trace
    geometry = candidate(d,a,0)
    held,stats = compressed(d,geometry)
    assert held is not None and abs(stats['pressure_angle']-row['pressure_angle'])<1.e-9
    C,patches,G = cone_for_grasp(d,held)
    assert abs(_beta(G,np.r_[d.n@held[1][:3,:3],np.zeros(3)])-row['beta'])<1.e-8
    data = acquired(d.cam,*held)
    preview = carry(d.cam,lambda t:held)
    evidence = interface(d.cam,[preview(i/2.) for i in range(30,65,4)])
    return geometry,held,data,patches,G,centers(d,held),evidence


def terminal(d,held,data,X,R):
    P = pose(R,d.W*(X-R@data[3]))
    M = P@np.linalg.solve(held[1],held[2])
    angle = np.rad2deg(Rotation.from_matrix(R@held[1][:3,:3].T).magnitude())
    return (held[0],P,M),float(angle)


def scan(args):
    folder,keys,x,d,distance = prepare(args.scene,args.tag,vars(args))
    rows = source(d,keys,args.source,folder)
    reference = visual(d,np.eye(4),None,None)
    pool = []
    for row in rows[:args.count]:
        geometry,held,data,patches,G,c,evidence = recover(d,row)
        print('source',row['id'],'preview',evidence['minimum'],'static',footprint(d,held,c)[0])
        if evidence['minimum']<=0.:
            continue
        choices = []
        ins = [norm.mean(0)/np.linalg.norm(norm.mean(0)) for pts,norm in patches]
        for j,(X,R,record) in enumerate(options(d,data,distance,patches)):
            state,angle = terminal(d,held,data,X,R)
            margin,area = footprint(d,state,c)
            if margin.min()<=0.:
                continue
            obs = visual(d,state[2],state[0],state[1])
            shape = obs[:4]/reference[:4]
            rays = apply(state[1],c)
            rays /= np.linalg.norm(rays,axis=1,keepdims=True)
            dot = (ins*(rays@state[1][:3,:3])).sum(1)
            choices.append(dict(id=row['id'],record=record,angle=angle,margin_px=margin.tolist(),
                  area_px2=area[:,:3].tolist(),shape=shape.tolist(),X=X.tolist(),R=R.tolist(),dot=dot.tolist()))
        print('options',j+1,'positive',len(choices),'elapsed',perf_counter()-d.start)
        if choices:
            for threshold in (0.,.55,.65,.7,.75,.8):
                use = [r for r in choices if r['shape'][0]>=threshold]
                if use:
                    best = max(use,key=lambda r:min(r['margin_px'])-.03*r['angle'])
                    print('photo',threshold,'eligible',len(use),'best',best['margin_px'],best['record']['endpoint_id'],
                          np.round(best['shape'],2),round(best['angle'],2),np.round(best['dot'],2))
            pool.extend(choices)
    save(folder/'terminal.json',pool)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','pineapple','broccoli'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--count',type=int,default=1)
    scan(p.parse_args())
