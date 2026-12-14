"""Establish entry compatibility for each independently verified grip before further search."""
from pinch_floor import OUT,read,save,prepare,sha,argparse
from pinch_floor_endpoints import source,recover
from pinch_floor_ray import Flight
from pinch_approach_entry import bind


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    assert a.verified.isidentifier()
    src = OUT/a.verified/folder.name
    summary = read(src/'summary.json')
    parent = OUT/summary['routes']/folder.name
    assert sha(parent/'proposals.json')==summary['sha256']
    meta = read(parent/'settings.json')
    assert meta['inputs']==keys
    rows = source(d,keys,meta['parameters']['source'],folder)
    reports = {}
    for line in summary['trials']:
        if 'rejected' in line or line['id'] in reports:
            continue
        idx = line['index']
        rec = read(src/'checks'/f'route_{idx}.json')
        task,check = rec['trial'],rec['checks']
        row, = [r for r in rows if r['id']==task['id']]
        geometry,held,data,patches,G,c,evidence = recover(d,row)
        path = Flight(d,data,task['endpoint']).bind(task['controls'])
        plan = path,task['endpoint']['record'],check['certificate'],evidence,check['measure']['visible_contact']
        entry,info = bind(d,geometry,row,plan)
        reports[row['id']] = dict(verified_route=idx,viable=entry is not None,assessment=info)
        print(row['id'],entry is not None,info['open_tip_window'] if entry is not None else info)
        save(folder/(row['id']+'.json'),reports[row['id']])
    assert reports
    save(folder/'summary.json',reports)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('verified')
    run(p.parse_args())
