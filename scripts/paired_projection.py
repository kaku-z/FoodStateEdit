"""One fixed source support and the same 11 paired actions in the two decoders."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np

T=Path(__file__).resolve().parents[1]/'outputs/pickup_transfer_20261213'
MODES=('control','ltx','vace')


def delta(d,name):
    return d['ray1'][name]-d['baseline'][name]


def breakdown(d):
    q={n:delta(d,n) for n in ['C','J','weak','reversed','common_J']}
    old,new=(d['shifts'][side] for side in ('baseline','ray1'))
    assert len(old)==len(new)==9
    q['change_due_to_loss']=-q['weak']-2*q['reversed']
    assert abs(q['C']+q['change_due_to_loss']-q['J'])<1.e-9
    assert abs(q['common_J']+d['net_single']-q['J'])<1.e-9
    q['single']=d['net_single']
    q['identical_offset_min']=min(np.subtract(new,old))
    q['identical_offset_max']=max(np.subtract(new,old))
    q['independent_offset_min']=min(new)-max(old)
    q['independent_offset_max']=max(new)-min(old)
    return q


def average(D):
    result={name:float(np.mean([d[name] for d in D])) for name in D[0]}
    assert all(np.isfinite(x) for x in result.values())
    return result


def main(label):
    root=T/'visible_contrast'
    files={m:root/(m+'.json') for m in MODES}
    rows={m:json.loads(p.read_text('utf8')) for m,p in files.items()}
    fixed=rows['control']
    keys=list(fixed['cases'])
    photos=sorted({key.split('_')[0] for key in keys})
    assert len(keys)==11 and len(photos)==6
    for item in rows.values():
        assert item['protocol_sha256']==fixed['protocol_sha256'] and item['shifts_px']==fixed['shifts_px']
        assert set(item['cases'])==set(keys)
        for key,ref in fixed['cases'].items():
            r=item['cases'][key]
            assert ref['denominator']==r['denominator'] and ref['support_sha256']==r['support_sha256']
            assert [t['frame'] for t in r['frames']]==list(range(30,65))
    info={'sha256':{m:hashlib.sha256(p.read_bytes()).hexdigest() for m,p in files.items()},
          'frames':[30,64],'shifts_px':fixed['shifts_px'],'scopes':{}}
    for scope in ['mean','terminal']:
        report={}
        for m,rec in rows.items():
            by={k:breakdown(rec['cases'][k][scope]) for k in keys}
            for k,q in by.items():
                raw=breakdown(fixed['cases'][k][scope])
                assert abs(q['C']-raw['C'])<1.e-9
                q['gain_beyond_control']=q['J']-raw['J']
                q['common_beyond_control']=q['common_J']-raw['common_J']
                q['single_beyond_control']=q['single']-raw['single']
                assert abs(q['gain_beyond_control']-q['common_beyond_control']-q['single_beyond_control'])<1.e-9
            photo={p:average([q for k,q in by.items() if k.split('_')[0]==p]) for p in photos}
            a=average(list(by.values()))
            assert abs(a['J']-rec[scope]['delta_J'])<1.e-8
            report[m]=dict(action_mean=a,photo_mean=average(list(photo.values())),
              global_shifts=breakdown(rec[scope]),by_photo=photo,by_action=by,
              leave_one_photo={p:average([v for k,v in photo.items() if k!=p]) for p in photo})
            print(scope,m,'dC dJ gain_beyond_control photo_mean',*[round(v,6) for v in (a['C'],a['J'],a['gain_beyond_control'],report[m]['photo_mean']['J'])])
        common={}
        for key in keys:
            common[key]=[report[m]['by_action'][key]['J'] for m in MODES]
        info['scopes'][scope]=dict(report,positive_in_both=[k for k,v in common.items() if min(v[1:])>1.e-10],
                negative_in_both=[k for k,v in common.items() if max(v[1:])< -1.e-10],
                mixed=[k for k,v in common.items() if min(v[1:])<0<max(v[1:])])
    dest=T/label
    dest.mkdir()
    with (dest/'effects.json').open('x',encoding='utf8') as f:
        json.dump(info,f,ensure_ascii=False,indent=2,allow_nan=False)
    with (dest/'paired.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(('scope','mode','key',*a.keys()))
        for scope,d in info['scopes'].items():
            for m in MODES:
                for key,r in d[m]['by_action'].items():
                    assert list(r)==list(a)
                    w.writerow((scope,m,key,*r.values()))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    main(sys.argv[1])
