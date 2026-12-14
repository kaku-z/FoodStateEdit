"""Dense verification of ranked fork contacts on six development scenes only."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from skewer_core import (T, np, Path, jobs, save, sha, read, scene, neighbour_trace)
from skewer_view import signatures, exposure
from skewer_verify import grip_support, assess, gap_summary

LIMIT = 3


def check_group(name):
    path = T/name
    assert path.name.startswith('skewer_') and path.resolve().parent == T.resolve()
    return path


def verify_files(protocol):
    assert protocol['cases']==jobs()
    for name,h in protocol['files'].items():
        assert sha(Path(__file__).with_name(name))==h


def verify(g, record):
    assert record['key']==g.key
    baseline = record['baseline']
    assert np.array_equal(g.C,baseline['contact']) and np.array_equal(g.depth,baseline['depths'])
    signatures(g)
    assert abs(exposure(g,g.C)['cost']-baseline['exposure']['cost'])<1.e-12
    baseline['support'] = grip_support(g,g.C,g.depth)
    baseline['columns65'] = gap_summary(neighbour_trace(g,g.P))
    print(g.key,'source support',baseline['support']['status'],'columns',baseline['columns65'],flush=True)
    log,accepted = [],[]
    count = Counter()
    for i,row in enumerate(record['selected']):
        item = assess(g,row,baseline)
        status = item if isinstance(item,str) else 'eligible'
        entry = dict(index=i,id=row['id'],status=status)
        count[status] += 1
        if status=='eligible':
            accepted.append(item)
            entry['cost'] = item['cost']
        log.append(entry)
        if len(accepted)>=LIMIT:
            break
        if (i+1)%16==0:
            print('  ',g.key,len(log),dict(count),flush=True)
    best = min(accepted,key=lambda x:x['cost']) if accepted else None
    assert len(log)==sum(count.values())
    print(g.key,'tested',len(log),dict(count),'old late',baseline['exposure']['late']['loss'],
          'new late',best['exposure']['late']['loss'] if accepted else None,flush=True)
    return dict(key=g.key, status='accepted' if best else 'no_feasible_improvement',
                baseline=baseline, selected=best, screened=record['candidates'], ranked=record['feasible'],
                rough_rejections=record['rejected'], tested=len(log), totals=dict(count), checks=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rank')
    ap.add_argument('out')
    args = ap.parse_args()
    src,root = check_group(args.rank),check_group(args.out)
    ranking = read(src/'protocol.json')
    verify_files(ranking)
    files = dict(ranking['files'])
    for p in (Path(__file__),Path(__file__).with_name('skewer_verify.py')):
        files[p.name]=sha(p)
    root.mkdir()
    cases=jobs()
    records={j['key']:sha(src/j['key']/'rank.json') for j in cases}
    protocol=dict(cases=cases, rank=args.rank, input_sha256=records, files=files,
        utc=datetime.now(timezone.utc).isoformat(), limit=LIMIT, shortlist=192,
        method='Minimum exact cost among first three eligible candidates, or among all eligible if fewer. No cases dropped.')
    save(root/'protocol.json',protocol)
    solutions={}
    for job in cases:
        key=job['key']
        out=root/key
        record=src/key/'rank.json'
        assert sha(record)==records[key]
        result=verify(scene(job,out),read(record))
        save(out/'solution.json',result)
        solutions[key]=sha(out/'solution.json')
    verify_files(protocol)
    save(root/'solutions.json',dict(solutions=solutions,protocol_sha256=sha(root/'protocol.json')))


if __name__=='__main__':
    main()
