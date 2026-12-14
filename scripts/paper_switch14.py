"""Read a fixed plate three ways. All scores come from the decoded-video traces."""
from paper_crossmodel14 import *
import base64,io
from PIL import Image

SOURCES=['ltx','vace','wan22','h3ref']
FAMILY={'ltxstock':'ltx','h3fl':'h3ref','ltx':'ltx','vace':'vace','wan22':'wan22','h3ref':'h3ref'}
DISH='broccoli'
STUDY='71ed9c5bb876d64d351757da5f4eebb63ca317dc3bd6768dba1be0c783e32c55'

def extension(folder,stock):
    source=read(folder/'trace.json')['details']
    assert len(source)==117
    data=read(stock/'records.json')
    assert len(data)==117
    for k,r in data.items():
        if k in source:
            assert r['sha']==source[k]['sha']
        else:
            source[k]=r
    assert len(source)==208
    return source

def three(entries):
    assert len(entries)==3
    m=np.array(entries,dtype=float)
    assert m.shape==(3,65,3) and np.isfinite(m).all() and m.min()>=0
    score=m[:,55:65].mean(1)
    x=np.diag(score)
    b=np.where(np.eye(3,dtype=bool),-np.inf,score)
    gap_row=x-b.max(1)
    gap_col=x-b.max(0)
    assert np.allclose((3*x-score.sum(1)).sum(),(3*x-score.sum(0)).sum())
    return [dict(target=i,diagonal=float(x[i]),row_margin=float(gap_row[i]),column_margin=float(gap_col[i]),
       margin=float(min(gap_row[i],gap_col[i])),largest_in_clip=int(gap_row[i]>0),
       largest_when_requested=int(gap_col[i]>0),both=int(gap_row[i]>0 and gap_col[i]>0)) for i in range(3)]

def read_plans(records):
    select={}
    for ident,r in records.items():
        q=r['task']
        if q['arm'] not in ('locate','locate3d'):
            continue
        assert q['part']=='choice' and q['key'] in CHOICE and int(q['seed']) in [11,23,47]
        model=q['model']
        name=FAMILY[model]
        key=name+'/'+str(q['seed'])
        pos=CHOICE.index(q['key'])
        role='native' if name!=model else ('photo' if q['arm']=='locate' else 'planned')
        assert (role=='planned')==bool(q['control'])
        assert sha(ROOT/r['raw'])==r['sha']
        if key not in select:
            select[key]={}
        if role not in select[key]:
            select[key][role]=[None]*3
        assert select[key][role][pos] is None
        select[key][role][pos]=(ident,r)
    return select

def evaluate(records,complete):
    tables=[];totals=[]
    groups=read_plans(records)
    assert set(groups)==({'ltx/11','ltx/23','ltx/47','vace/11','wan22/11','h3ref/11'} if complete else {'ltx/11','ltx/23','ltx/47'})
    menu={}
    samples={}
    for group in sorted(groups):
        model,seed=group.split('/')
        arms=groups[group]
        assert set(arms)==({'photo','planned','native'} if complete and model in ['ltx','h3ref'] else {'photo','planned'})
        prompts=[r['task']['prompt'] for ident,r in arms['photo']]
        assert len(set(prompts))==3 and len(set(t.replace(k.replace('_',' '),'[position]') for t,k in zip(prompts,CHOICE,strict=True)))==1
        bundle=dict(frames=read_indices(model).tolist(),n=LENGTH[model],prompts=prompts,arms={})
        for role,items in arms.items():
            ids=[]
            for i,(ident,r) in enumerate(items):
                assert r['task']['prompt']==prompts[i] and ident not in samples
                ids.append(ident)
                samples[ident]=dict(path=r['raw'],sha=r['sha'])
            data=dict(files=ids)
            for field in ('d','m'):
                arrays=[]
                for k,r in items:
                    a=r['source']['10'] if field=='d' else r['motion']
                    series=np.array(a['curves'])
                    scores=a['late' if field=='d' else 'motion']
                    assert np.allclose(series[55:].mean(0),scores['scores'],atol=1.e-6,rtol=0)
                    arrays.append(series)
                rows=three(arrays)
                details=dict(model=model,seed=int(seed),condition=role,metric=field)
                for row,ident in zip(rows,ids,strict=True):
                    tables.append(dict(**details,id=ident,key=CHOICE[row['target']],**row))
                attrs=({k:sum(r[k] for r in rows) for k in ('largest_in_clip','largest_when_requested','both')})
                totals.append(dict(**details,**attrs,n=3,worst_margin=min(r['margin'] for r in rows)))
                data[field]=dict(series=np.round(np.array(arrays),5).tolist(),tests=rows)
            bundle['arms'][role]=data
        menu[group]=bundle
    assert len(samples)==(48 if complete else 18)
    return menu,samples,tables,totals

def study(out,complete,source,stock):
    assert __debug__ and sha(ROOT/'docs/PICKUP_SWITCH_20261214.md')==STUDY
    spec()
    rows=extension(P/'cross'/source,P/'cross'/stock) if complete else {uid(r['task']):r for r in collect(['archive','p14s','ct14s'])}
    menu,samples,table,totals=evaluate(rows,complete)
    out.mkdir(parents=True)
    dumpcsv(out/'directions.csv',table)
    dumpcsv(out/'counts.csv',totals)
    buf=io.BytesIO()
    Image.fromarray(photos()[DISH]).save(buf,format='PNG')
    data=dict(menu=menu,files=samples,sites=SITES[DISH],photo=base64.b64encode(buf.getvalue()).decode(),
              study=STUDY,program=sha(Path(__file__)),full=complete)
    with (out/'data.json').open('x',encoding='utf-8') as f:
        json.dump(data,f,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    for q in totals:
        if q['metric']=='d':
            print(q['model'],q['seed'],q['condition'],*(q[k] for k in ('largest_in_clip','largest_when_requested','both')), 'margin %.1f'%q['worst_margin'])
    print('videos',len(samples),'data sha',sha(out/'data.json'))

if __name__=='__main__':
    assert sys.argv[1] in ('ltx','all') and all(x.isalnum() for x in sys.argv[1:])
    study(P/'switch'/sys.argv[2],sys.argv[1]=='all',*sys.argv[3:])
