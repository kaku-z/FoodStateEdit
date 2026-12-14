"""Plan-referenced diagnostics on authenticated native RGB decodes, separate from D and M."""
from paper_effects14 import *
import ablation_flat_contrast as plane
import ablation_pose_cache as pose
import ablation_source_measure as src

def paths(book,key,seed,arms):
    bundle=[book[key,seed,a] for a in arms]
    assert len({x['task']['prompt'] for x in bundle})==1 and len({x['task']['photo_path'] for x in bundle})==1
    r={a:ROOT/x['raw'] for a,x in zip(arms,bundle,strict=True)}
    assert all(sha(r[a])==x['sha'] for a,x in zip(arms,bundle,strict=True))
    return r

def planpair(k,seed,period,b,model,left,right,fields):
    a=b[fields[0]]
    c=b[fields[1]]
    assert abs(c['J']-a['J']-b['delta_J'])<1.e-9
    assert abs(c['common_J']-a['common_J']-b['common_delta'])<1.e-9
    assert abs(b['delta_J']-b['common_delta']-b['net_single'])<1.e-9
    w=b['sensitivity']
    r=dict(key=k,photo=k.split('_')[0],seed=seed,model=model,period=period,test=right+'-'+left,
           left=left,right=right,J0=a['J'],J1=c['J'],C0=a['C'],C1=c['C'],Q0=a['Q'],Q1=c['Q'],
           delta_J=b['delta_J'],delta_C=b['delta_C'],shared_C=b['common_C'],shared_delta=b['common_delta'],single_delta=b['net_single'])
    for i in (1,2):
        x=w[str(i)]
        for title in ('common_shift','independent_shifts'):
            for edge,v in zip(['low','high'],x[title],strict=True):
                r[title+'_'+str(i)+'px_'+edge]=v
    return r

def effects(key,model,period,b):
    assert model=='ltx' and set(b['cells'])==set(pose.ARMS)
    index={'a0t0':'a0t0','a1t0':'a1t0','a0t1':'a0t1','full':'a1t1'}
    assert set(index)==set(JOINT) and tuple(index.values())==pose.ARMS
    out=[]
    for z in ['J','C','common4_J','other_J']:
        cells={a:b['cells'][index[a]][z] for a in JOINT}
        checks=b['effects'][z]
        for name,w in FACTOR.items():
            number=sum(cells[a]*weight for a,weight in w.items())
            assert abs(number-checks['time' if name=='clock' else name])<1.e-8
        out.append(dict(key=key,photo=key.split('_')[0],seed=11,model=model,period=period,test=z,
                        **cells,angle=checks['angle'],clock=checks['time'],interaction=checks['interaction']))
    return out

def srow(k,s):
    m=s['mask']
    row=dict(key=k,photo=k.split('_')[0],seed=11,model='ltx',period='late',test='exposure',
        donors=m['donors'],reason=','.join(s['reasons']),eligible=m['source_pixels'])
    fields=['beta','beta_common','beta_photo','residual','luma_ratio']
    for field in fields:
        for arm in ['full','no_ambient','keep_photo']:
            row[field+'_'+arm]=s['arms'][arm][field] if s['arms'] is not None else None
        for arm in ['no_ambient','keep_photo']:
            row[field+'_full_minus_'+arm]=-s['deltas'][arm][field] if s['deltas'] is not None else None
    return row

def summaries(rows,measures):
    contrasts=[]
    for model,period,t in sorted({(r['model'],r['period'],r['test']) for r in rows}):
        rr=[r for r in rows if (r['model'],r['period'],r['test'])==(model,period,t)]
        assert len({q['key'] for q in rr})==10
        for m in measures:
            stat,actions,photos=estimate([(r['photo'],r['key'],r[m]) for r in rr])
            contrasts.append(dict(model=model,period=period,test=t,measure=m,**stat,**photos))
    return contrasts

def score(model,part,tags,out):
    assert not out.exists() and model in SETS
    data=collect(tags)
    book={(x['task']['key'],x['task']['seed'],x['task']['arm']):x for x in data
          if x['task']['part']=='paired' and x['task']['model']==model}
    out.mkdir(parents=True)
    rows=[];fac=[]
    for k in ACTIONS:
        if part=='flat':
            for seed in SETS[model]:
                raw=paths(book,k,seed,['flat','full'])
                _,v=plane.score_pair(k,decode(raw['flat'],model,False),decode(raw['full'],model,False))
                save(out/(k+'_'+str(seed)+'.json'),v)
                for period in ['mean','terminal']:
                    rows.append(planpair(k,seed,period,v[period],model,'flat','full',('flat','full')))
        elif part=='pose':
            ca=pose.load_cache(k)
            arms=['a0t0','a1t0','a0t1','full'] if model=='ltx' else ['a0t0','full']
            raw=paths(book,k,11,arms)
            videos={('a1t1' if a=='full' else a):decode(p,model,False) for a,p in raw.items()}
            if model=='ltx':
                v=pose.score_cached(ca,videos)
                for period in ['mean','terminal']:
                    fac.extend(effects(k,model,period,v[period]))
                    for name,a,b in pose.EDGES:
                        rows.append(planpair(k,11,period,v[period]['pairs'][name],model,a,b,('left','right')))
            else:
                v=pose.score_pair(ca,'a0t0','a1t1',videos['a0t0'],videos['a1t1'])
                for period in ['mean','terminal']:
                    rows.append(planpair(k,11,period,v[period],model,'a0t0','a1t1',('left','right')))
            save(out/(k+'.json'),v)
            del videos
        else:
            assert part=='source' and model=='ltx'
            raw=paths(book,k,11,['full','no_ambient','keep_photo'])
            s=src.score_movies(k,raw,model)
            rows.append(srow(k,s))
            save(out/(k+'.json'),s)
        print(k,model,part,len(rows),flush=True)
    dumpcsv(out/'cases.csv',rows)
    if part=='source':
        names=[q for q in rows[0] if q.startswith(('beta','residual','luma_ratio'))]
    else:
        names=[q for q in rows[0] if q not in {'key','model','photo','test','period','left','right','seed'}]
    dumpcsv(out/'statistics.csv',summaries(rows,names))
    if fac:
        dumpcsv(out/'factorial.csv',fac)
        dumpcsv(out/'effects.csv',summaries(fac,[*JOINT,'angle','clock','interaction']))
    save(out/'receipt.json',dict(lock=LOCK,model=model,part=part,tags=tags,script=sha(Path(__file__)),
            sha256={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[3].isalnum()
    score(sys.argv[1],sys.argv[2],sys.argv[4:],P/'supplement'/sys.argv[3])
