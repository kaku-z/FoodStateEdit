"""Reapply the native closure sweep *before* the existing shortlist for rejected static archives."""
from time import perf_counter
import json
from force_extra import run, prepare, DEST, read, save, sha, argparse, BUDGET, H, MU, force_grip
from force_extra_witness import witness
from force_motion import reconstruct
from force_balance import pressure_clear


def closure(src,name,tag,prev):
    folder,keys,_,d,_ = prepare(src,tag)
    parent = DEST/prev/folder.name
    meta = read(parent/'search.json')
    assert meta['inputs']==keys and meta['source']==force_grip.provenance()
    assert (meta['budget_mg'],meta['h_W'],meta['mu'])==(BUDGET,H,MU)
    assert sha(parent/'ranked.json')==meta['archive_sha256']
    rows = read(parent/'ranked.json')
    assert len(rows)==meta['ranked']>0 and meta['static_pass']==0
    assert all(0.<=r['beta']<1./BUDGET for r in rows)
    assert len(set(r['id'] for r in rows))==len(rows)
    survivors = []
    projected = 0
    with (folder/'closing.jsonl').open('x',encoding='utf-8') as out:
        for i,row in enumerate(sorted(rows,key=lambda r:-r['beta'])):
            candidate,_ = reconstruct(d,row)
            gap = pressure_clear(d,candidate,row['pressure_angle'])
            assert -1.<gap<10.
            if 'closing_clearance_W' in row:
                assert abs(gap-row['closing_clearance_W'])<1.e-8
            keep = gap>=.001
            if keep:
                survivors.append(row)
                projected += int(row['projected_fraction']>0.)
            print(json.dumps(dict(id=row['id'],beta=row['beta'],closing_clearance_W=gap,
                  keep=keep,projected_fraction=row['projected_fraction']),allow_nan=False),file=out)
            if (i+1)%250==0:
                print(i+1,'of',len(rows),'clear',len(survivors),'seconds',perf_counter()-d.start,flush=True)
    save(folder/'ranked.json',survivors)
    top = witness(d,survivors[0]) if survivors else None
    save(folder/'search.json',dict(inputs=keys,source=force_grip.provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
                  parent_version=prev,parent_search=meta,archive_sha256=sha(folder/'ranked.json'),
                  checked=len(rows),ranked=len(survivors),static_pass=0,projected=projected,
                  top_clear_static=top,elapsed_s=perf_counter()-d.start))
    if not survivors:
        save(folder/'result.json',dict(status='rejected',reason='neighbour_during_press',checked=len(rows)))
    print('clear',len(survivors),'of',len(rows),'projected',projected,
          'best',None if top is None else (top['id'],top['static']['beta']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=['s07','s08'])
    parser.add_argument('tag')
    parser.add_argument('--previous',required=True)
    a=parser.parse_args()
    run(a.scene,'closure',a.tag,a.previous,action=closure)

