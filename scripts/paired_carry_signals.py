"""Keep matched conditions, counting one photograph once alongside one action once."""
from carry_contrast import protocol,sha,read,np,T,sys,Path
from prepare_projected_pickup import save
import csv


def means(rows):
    assert len(rows)>0
    a=np.array([[r[k] for k in ('J0','J1','common','unique')] for r in rows])
    assert np.max(abs(a[:,1]-a[:,0]-a[:,2]-a[:,3]))<1.e-8
    j0,j1,shared,unique=a.mean(0)
    return dict(total=len(rows),before=j0,after=j1,delta=j1-j0,common=shared,only_one=unique,
                increase=int((a[:,1]>a[:,0]).sum()),decrease=int((a[:,1]<a[:,0]).sum()))


def readout(mode):
    contrast=read(T/'carry_contrast'/(mode+'.json'))
    time=read(T/'carry_rhythm'/mode/'summary.json')
    p=T/'carry_return'
    done=read(p/mode/'complete.json')
    assert sha(p/done['summary'])==done['sha256']
    exposure=read(p/done['summary'])
    assert set(contrast['cases'])==set(time['cases'])==set(exposure['cases'])
    rows=[]
    for q in protocol():
        k=q['key']
        scene,tool=k.split('_')
        r=contrast['cases'][k]['mean']
        a,b=time['cases'][k]
        ret=exposure['cases'][k]['windows']['late']
        row=dict(model=mode,photo=scene,tool=tool,key=k,C0=r['baseline']['C'],C1=r['carry']['C'],
            J0=r['baseline']['J'],J1=r['carry']['J'],dJ=r['delta_J'],common=r['common_delta'],unique=r['net_single'])
        for i,arm in enumerate([a,b]):
            assert arm['status'] in ('observed','unresolved')
            good=arm['status']=='observed'
            row['onset'+str(i)]=arm['clocks']['28']['onset'][1] if good else None
            row['note'+str(i)]=' | '.join(map(str,arm['flags'] if good else arm['reasons']))
        row['beta0']=ret['arms']['original']['beta'] if ret['arms'] is not None else None
        row['beta1']=ret['arms']['coupled1']['beta'] if ret['arms'] is not None else None
        row['source_excluded']=' | '.join(ret['reasons'])
        rows.append(row)
    assert len(rows)==10
    assert sum(r['onset0'] is not None and r['onset1'] is not None for r in rows)==time['paired']['28']['n']
    assert sum(r['beta0'] is not None for r in rows)==exposure['summary']['late']['pairs']
    groups={s:means([r for r in rows if r['photo']==s]) for s in sorted({r['photo'] for r in rows})}
    assert len(groups)==6
    region={s:means([r for r in rows if r['tool']==s]) for s in ('fork','spoon','chopsticks')}
    equal={f:float(np.mean([g[f] for g in groups.values()])) for f in ('before','after','delta','common','only_one')}
    action=means(rows)
    assert abs(action['delta']-contrast['mean']['delta_J'])<1.e-9
    print(mode,action,equal,'dJ per tool',[(k,v['delta']) for k,v in region.items()],flush=True)
    return rows,dict(actions=action,photos=groups,equal_photo=equal,by_utensil=region)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    d=T/sys.argv[1]
    d.mkdir()
    a,l=readout('ltx')
    b,v=readout('vace')
    assert all(r['key']==s['key'] and abs(r['C0']-s['C0'])+abs(r['C1']-s['C1'])<1.e-9 for r,s in zip(a,b,strict=True))
    w=[r['key'] for r,s in zip(a,b,strict=True) if r['dJ']>0 and s['dJ']>0]
    print(w)
    with (d/'paired.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(a[0]))
        writer.writeheader()
        writer.writerows(a+b)
    save(d/'counts.json',dict(ltx=l,vace=v,positive_both=w,protocol=sha(T/'carry_contrast/protocol.json'),code=sha(Path(__file__)),csv=sha(d/'paired.csv')))
