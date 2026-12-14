"""Pair-by-pair paper readouts. The generation jobs never import this module."""
from paper_effects14 import *
from paper_contour14 import PROTOCOL as BOUNDARY
from paper_switch14 import FAMILY
from paper_travel14 import POLICY
from paper_parallax14 import PROTOCOL as INSIDE

OUT=P/'tables'
FAMILIES={'ltx':'LTX-2.5','vace':'Wan2.1 VACE','wan22':'Wan2.2 VACE','h3ref':'MiniMax-H3'}
ROLES={'native':'Native','photo':'Photo','planned':'Solid'}
SOURCE_NAME={'image':'Photo','flat':'Plane','full':'Solid'}
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def rowset(p,keys,where):
    t=readcsv(p)
    rows=[r for r in t if all(r[k]==v for k,v in where.items())]
    out={tuple(r[k] for k in keys):r for r in rows}
    assert len(out)==len(rows)>0,(p,keys,where)
    return out
def texrows(file,rows):
    with file.open('x',encoding='utf8',newline='\n') as f:
        assert rows
        for r in rows:
            if r=='rule':
                f.write(r'\midrule'+'\n')
            else:
                assert len(r)==len(rows[0]),r
                f.write(' & '.join(str(s) for s in r)+r' \\'+'\n')
def resample(entries,attribute):
    return estimate([(r['photo'],r['key'],float(r[attribute])) for r in entries])[0]
def paired(rows,a,b,cols):
    # Positive when the first named arm beats the second.
    A={(r['key'],r['seed']):r for r in rows if r['arm']==a}
    B={(r['key'],r['seed']):r for r in rows if r['arm']==b}
    assert A.keys()==B.keys() and len(A)>0
    out=[]
    for k,x in A.items():
        y=B[k]
        assert x['photo']==y['photo'] and x['prompt']==y['prompt']
        z=dict(photo=x['photo'],key=k[0],seed=k[1],a=a,b=b)
        for f in cols: z[f]=float(x[f])-float(y[f])
        out.append(z)
    return out
def balanced(rows,cols,need):
    assert len(rows)==need and set(r['key'] for r in rows)==set(ACTIONS)
    d={f:resample(rows,f) for f in cols}
    assert all(x['photos']==6 and x['actions']==10 and x['n']==need for x in d.values())
    return d
def transitions(data,field):
    a=np.array([r[field] for r in data])
    assert set(a)<=set([-1.,0.,1.])
    return int((a>0.).sum()),int((a<0.).sum())
def fm(x):
    return f'{x:.1f}'
def ci(q):
    return f"[{q['interval025']:.1f}, {q['interval975']:.1f}]"
def headline(dest,models):
    clips=[];levels=[];effects=[];table=[];diff=[];joint=[];table2=[]
    fields=['d','m','d_first','m_first','t_visible','m_corrected','d6','d14','H','W','H0','d_target','d_refs','m_target','m_refs']
    for model in models:
        name=FAMILIES[model]
        here=['p14m','p14f','p14a','p14r','ct14l'] if model=='ltx' else ['p14v','p14w','ct14v']
        allrecords=collect(['archive','p14s','ct14s',*here])
        order={}
        for folder in ('first',model):
            r=read(P/'order'/folder/'measurements.json')
            assert r['script']==sha(ROOT/'scripts/paper_moving14.py') and r['lock']==LOCK
            for h in r['rows']:
                assert h['id'] not in order
                order[h['id']]=h
        disk=read(P/'disk_audit.json')
        assert disk['lock']==LOCK
        by=[]
        for r in allrecords:
            t=r['task']
            if t['model']==model and t['part']=='paired' and t['arm'] in ROWS:
                rec=flatten(r,disk['cases'])
                assert rec['id']==uid(t) and rec['id'] in order
                assert sha(ROOT/r['raw'])==r['sha'] and rec['seed'] in SETS[model]
                for f in ['H','W','H0']:
                    rec[f]=order[rec['id']][f]
                assert all(rec[f] is not None for f in fields),rec['id']
                by.append({**rec,'prompt':t['prompt']})
        n=10*len(SETS[model])
        assert len(by)==3*n and len(lookup(by,'paired',model))==3*n
        clips.extend(by)
        if table: table.append('rule');diff.append('rule')
        for arm in ROWS:
            data=[q for q in by if q['arm']==arm]
            u=balanced(data,fields,n)
            r=dict(model=model,arm=arm,n=n,**{m:t['photo_mean'] for m,t in u.items()})
            for f in ['d_first','m_first']:
                r[f+'_count']=u[f]['positive_rows']
            levels.append(r)
            table.append([name if arm=='image' else '',SOURCE_NAME[arm],
                          f"{r['d_first_count']}/{n}",f"{r['m_first_count']}/{n}",
                          *[fm(r[k]) for k in ('d','m')],f"{100*r['t_visible']:.0f}\\%",f"{r['H']:+.3f}"])
        for a,b in [('full','image'),('full','flat'),('flat','image')]:
            q=paired(by,a,b,fields)
            u=balanced(q,fields,n)
            for m,t in u.items():
                row=dict(model=model,a=a,b=b,metric=m,**t)
                if m in ('d_first','m_first'):
                    row['new'],row['lost']=transitions(q,m)
                effects.append(row)
            label=SOURCE_NAME[a]+' $-$ '+SOURCE_NAME[b]
            diff.append([name if b=='image' and a=='full' else '',label,
                         fm(u['d']['photo_mean']),ci(u['d']),fm(u['m']['photo_mean']),ci(u['m'])])
            for r in q:joint.append(dict(model=model,**r))
        surf=P/'surface'/(model+'1')
        meta=read(surf/'complete.json')
        assert meta['plan']==BOUNDARY and meta['script']==sha(ROOT/'scripts/paper_contour14.py')
        assert all(h==sha(surf/p) for p,h in meta['files'].items())
        vals=rowset(surf/'statistics.csv',['measure'],{'model':model})
        def G(m): return float(vals[m,]['photo_mean'])
        sup=P/'supplement'/('lplane' if model=='ltx' else 'vplane')
        assert sha(sup/'statistics.csv')==read(sup/'receipt.json')['sha256']['statistics.csv']
        J=rowset(sup/'statistics.csv',['measure'],{'period':'mean','model':model})
        def j(m): return float(J[m,]['photo_mean'])
        assert abs(j('delta_J')-j('shared_delta')-j('single_delta'))<1.e-8
        table2.append([name,f"{int(vals['G',]['positive_rows'])}/{n}",f"{G('G'):.2f}",f"{G('G0'):.4f}",f"{G('R'):.2f}",
                       f"{j('delta_J'):+.4f}",f"{j('shared_delta'):+.4f}",f"{j('single_delta'):+.4f}"])
    dumpcsv(dest/'primary_clips.csv',clips)
    dumpcsv(dest/'levels.csv',levels)
    dumpcsv(dest/'pairs.csv',joint)
    dumpcsv(dest/'matched_effects.csv',effects)
    for file,rows in [('within',table),('deltas',diff),('contours',table2)]:
        texrows(dest/(file+'.tex'),rows)
    print('main',models,len(clips),'movies',len(joint),'matched rows')

def parallax(dest,models):
    rows=[];raw=[];summary=[]
    for model in models:
        folder=P/'parallax'/(model+'1')
        check=read(folder/'complete.json')
        assert check['protocol']==sha(ROOT/'docs/PICKUP_INTERNAL_PARALLAX_20261214.md')==INSIDE
        assert check['script']==sha(ROOT/'scripts/paper_parallax14.py') and check['peak_residual_px']<1.e-7
        for f,h in check['files'].items():
            assert sha(folder/f)==h
        lookup=rowset(folder/'statistics.csv',['measure'],{'model':model})
        vals=readcsv(folder/'clips.csv')
        contour=rowset(P/'surface'/(model+'1')/'clips.csv',['key','seed'],{'model':model})
        assert len(vals)==len(contour)==len(SETS[model])*10
        for v in vals:
            g=contour[v['key'],v['seed']]
            assert v['raw_plane']==g['flat_raw'] and v['raw_solid']==g['full_raw']
        summary.extend(lookup.values())
        raw.extend(vals)
        def m(k): return float(lookup[k,]['photo_mean'])
        assert abs(m('W')-.5*(m('J_PP')+m('J_SS')-m('J_PS')-m('J_SP')))<1e-9
        assert abs(m('own_gap')-(m('J_SS')-m('J_PP')))<1e-9
        rows.append([FAMILIES[model],*(f"{m(k):.3f}" for k in ['C','J_PP','J_PS','J_SP','J_SS','W','W_control']),
                     f"{m('own_gap'):+.4f}"])
    texrows(dest/'interior.tex',rows)
    dumpcsv(dest/'surface_effects.csv',summary)
    dumpcsv(dest/'surface_pairs.csv',raw)
    print('interior',len(raw),'matched rows')

def transfer(dest):
    """All four paired backends at the single shared seed, plus two external baselines."""
    src=P/'cross/all1'
    traces=readcsv(src/'clips.csv')
    stock=readcsv(P/'cross/stock1/all.csv')
    assert len(traces)==len(stock)==117
    clips=traces+[r for r in stock if r['model']=='ltxstock' and r['seed']=='11']
    assert len(clips)==len({r['id'] for r in clips})==130
    path=P/'travel/all1'
    manifest=read(path/'manifest.json')
    assert manifest['formula']==POLICY and manifest['clips']==221 and sha(path/'clips.csv')==manifest['files']['clips.csv']
    travel=rowset(path/'clips.csv',['id'],{'seed':'11','part':'paired'})
    scores=rowset(P/'switch/all1/counts.csv',['model','condition','metric'],{'seed':'11'})
    assert len(scores)==20
    for r in clips:
        assert r['seed']=='11' and sha(ROOT/r['path'])==r['sha256']
        r['family']=FAMILY[r['model']]
        r['role']='native' if r['model']!=r['family'] else r['mode']
        if r['part']=='paired':
            q=travel[r['id'],]
            assert q['source_hash']==r['sha256'] and q['key']==r['key'] and q['arm']==r['role']
            r.update(S=float(q['S']),energy_coverage=float(q['energy_coverage']))
    fields=['d','m','d_first','m_first','m_corrected','S','energy_coverage','t_visible','f0_l1','f0_local_l1','d_target','d_refs','m_target','m_refs']
    table=[];levels=[];deltas=[];switches=[]
    for model,modelname in FAMILIES.items():
        if table:table.append('rule')
        subset=[{**r,'arm':r['role']} for r in clips if r['family']==model and r['part']=='paired']
        roles=['native','photo','planned'] if model in ('ltx','h3ref') else ['photo','planned']
        assert len(subset)==len(roles)*10
        for i,role in enumerate(roles):
            data=[r for r in subset if r['role']==role]
            u=balanced(data,fields,10)
            d=dict(model=model,role=role,n=10,**{m:t['photo_mean'] for m,t in u.items()})
            for metric in ['d','m']:
                f=metric+'_first'
                d[f+'_count']=u[f]['positive_rows']
                t=scores[model,role,metric]
                assert int(t['n'])==3
                d[metric+'_switch']=int(t['both'])
                switches.append(t)
            levels.append(d)
            label=ROLES[role] if role!='native' else {'ltx':'No LoRA','h3ref':'FL2VA'}[model]
            table.append([modelname if not i else '',label,f"{d['d_first_count']}/10",f"{d['m_first_count']}/10",
                          fm(d['d']),fm(d['m']),f"{d['S']:.3f}",fm(d['f0_local_l1']),
                          f"{d['d_switch']}/3",f"{d['m_switch']}/3"])
        for role in roles[:-1]:
            q=paired(subset,'planned',role,fields)
            e=balanced(q,fields,10)
            for m,t in e.items():
                row=dict(model=model,a='planned',b=role,metric=m,**t)
                if m in ('d_first','m_first'):
                    row['new'],row['lost']=transitions(q,m)
                deltas.append(row)
    assert len(levels)==10 and len(switches)==20
    dumpcsv(dest/'multi.csv',levels)
    dumpcsv(dest/'multi_changes.csv',deltas)
    dumpcsv(dest/'multi_pairs.csv',clips)
    dumpcsv(dest/'switch.csv',switches)
    texrows(dest/'transfer_rows.tex',table)
    print('cross',len(clips),'clips',len(levels),'rows')

def supplements(dest):
    """Tables use the original paired estimators and all matched actions."""
    data=readcsv(P/'statistics/estimates.csv')
    checks=read(P/'statistics/summary.json')
    assert checks['n']==262 and checks['locks']==LOCK
    for k,d in checks['files'].items():
        assert sha(P/'statistics'/k)==d
    motion=readcsv(P/'order/joined/effects.csv')
    assert read(P/'order/joined/receipt.json')['rows']==258
    for r in readcsv(dest/'levels.csv'):
        for key in ('d','m','H','m_corrected','d6','d14','t_visible'):
            x,=[q for q in (motion if key=='H' else data) if q['part']=='main' and q['model']==r['model'] and
                q['metric']==key and q['contrast']==r['arm']]
            assert abs(float(x['photo_mean'])-float(r[key]))<1e-8
    fmt=rowset(P/'formats/effects.csv',['contrast','metric'],{'part':'formats'})
    vis=[]
    for m,name in [('image','Photo'),('outline','Outlines'),('gray','Grayscale'),('full','Color')]:
        assert int(fmt[m,'d_first']['total'])==20
        vis.append([name,*(fmt[m,f]['positive_rows']+'/20' for f in ['d_first','m_first']),
                    *(fm(float(fmt[m,f]['photo_mean'])) for f in ('d','m')),f"{float(fmt[m,'H']['photo_mean']):+.3f}"])
    texrows(dest/'formats.tex',vis)
    angle=rowset(P/'supplement/lpose2/effects.csv',['test','measure'],{'period':'mean'})
    timing=rowset(P/'statistics/estimates.csv',['contrast','metric'],{'part':'factor','model':'ltx'})
    results=[]
    for k,label in [('a0t0','Base'),('a1t0','Angle'),('a0t1','Clock'),('full','Both'),
                     ('angle','Angle effect'),('clock','Clock effect'),('interaction','Interaction')]:
        if k=='angle':results.append('rule')
        t=timing[k,'onset']
        terms=[f"{float(angle[v,k]['photo_mean']):.3f}" for v in ['J','C','common4_J']]
        if int(t['n'])==0:
            assert not t['photo_mean']
            value='---'
        else:
            value=f"{float(t['photo_mean']):.2f}"
        results.append([label,*terms,value,t['n']+'/10'])
    texrows(dest/'pose_rows.tex',results)
    print('supplements',len(data),len(motion))

if __name__=='__main__':
    _,mode,tag=sys.argv
    assert __debug__ and tag.isalnum() and mode in ('ltx','both','all')
    cv2.setNumThreads(1)
    dest=OUT/tag
    dest.mkdir(parents=True)
    models=['ltx'] if mode=='ltx' else ['ltx','vace']
    headline(dest,models)
    parallax(dest,models)
    if mode=='all':
        transfer(dest)
        supplements(dest)
    save(dest/'receipt.json',dict(tags=TAGS,mode=mode,lock=LOCK,script=sha(Path(__file__)),hashes={f.name:sha(f) for f in dest.iterdir()}))
