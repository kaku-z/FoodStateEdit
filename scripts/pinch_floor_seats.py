"""Prioritise contact pairs having room on both sides of the projected mass centre."""
from pinch_floor import (np,OUT,save,read,sha,prepare,argparse,screen,project,STEP)
from pinch_floor_endpoints import source


def rank(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    rows = source(d,keys,a.source,folder)
    assert rows and all(r['beta']>.2 and r['radius_W']>0. and r['closing_clearance_W']>=.001 for r in rows)
    q = np.array([r['q'] for r in rows])
    batch,trace = screen(d,q,13)
    assert batch is not None and np.array_equal(batch['q'],q),trace
    tips = batch['contact']@batch['R'].transpose(0,2,1)*d.W+batch['X'][:,None]
    uv = project(tips,d.K)
    chord = uv[:,1]-uv[:,0]
    length = np.linalg.norm(chord,axis=1)
    assert length.min()>1.
    rel = project(d.center,d.K)-uv.mean(1)
    mid = np.linalg.norm(rel,axis=1)*2./length
    off = np.abs(rel[:,0]*chord[:,1]-rel[:,1]*chord[:,0])*2./length**2
    scored = []
    for i,r in enumerate(rows):
        if r['projected_fraction']<=0.:
            continue
        margin = min(r['margin_px'])
        bonus = (.15*min(4.,margin)+.045*min(1.,margin)*min(1.,r['radius_W']/.003))
        score = r['beta']+bonus/(1.+2.*mid[i]+off[i])
        scored.append(dict(r,seat_value=float(score),nominal_midpoint_halfspan=float(mid[i]),
                           nominal_line_halfspan=float(off[i])))
    ranked = sorted(scored,key=lambda z:-z['seat_value'])
    assert ranked
    save(folder/'ranked.json',ranked)
    save(folder/'source.json',dict(sha256=sha(OUT/a.source/folder.name/'ranked.json'),count=len(ranked)))
    for r in ranked[:5]:
        print(r['id'],r['margin_px'],'beta',r['beta'],'radius',r['radius_W'],
              'line',r['nominal_line_halfspan'],'mid',r['nominal_midpoint_halfspan'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    rank(p.parse_args())
