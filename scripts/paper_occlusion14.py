"""Keep all sites in the score and report where the *input* utensil can pass in front of them."""
from paper_effects14 import *
from PIL import Image
import hashlib

def overlap():
    data=read(P/'disk_audit.json')
    assert set(data['cases'])==set(ACTIONS+CHOICE) and data['lock']==LOCK
    v,u=np.mgrid[:480,:640]
    trace=[];rows=[]
    for key in ACTIONS+CHOICE:
        d=data['cases'][key]
        path=ROOT/d['source']
        assert sha(path)==d['sha']
        with np.load(path,allow_pickle=False) as npz:
            labels=npz['labels']
        assert labels.shape==(65,480,640) and np.array_equal(np.unique(labels),[0,1,2])
        for i,(x,y) in enumerate(SITES[d['photo']]):
            m=labels[:,(v-y)**2+(u-x)**2<=100]
            assert m.shape==(65,317)
            assert np.all(m[0]==(1 if i==d['slot'] else 0))
            s=dict(key=key,role='target' if i==d['slot'] else 'other',site=i,x=x,y=y)
            for t,items in enumerate(m):
                b,l,r=np.bincount(items,minlength=3).tolist()
                assert b+l+r==317
                trace.append(dict(**s,frame=t,plate_or_food=b,load=l,utensil=r))
            w=m[55:]
            rows.append(dict(**s,n=int(w.size),food_count=int((w==1).sum()),tool_count=int((w==2).sum()),
                    load=float((w==1).mean()),tool=float((w==2).mean()),covered=float((w>0).mean()),hash=d['sha']))
    assert len(rows)==39 and len(trace)==2535
    return rows,trace

def export(dest):
    cv2.setNumThreads(1)
    assert __debug__
    key='potato_spoon'
    rows,trace=overlap()
    dest.mkdir()
    dumpcsv(dest/'disks.csv',rows)
    dumpcsv(dest/'frames.csv',trace)
    d=read(P/'disk_audit.json')['cases'][key]
    with np.load(ROOT/d['source'],allow_pickle=False) as z:
        x=np.bitwise_xor.accumulate(z['xor'],axis=0)
    assert x.shape==(65,480,640,3)
    crop=[235,120,635,440]
    def img(name,a):
        assert a.shape==(480,640,3) and a.dtype==np.uint8
        with (dest/(name+'.png')).open('xb') as stream:Image.fromarray(a).crop(crop).save(stream,format='PNG')
    img('input',x[0]);img('ctrl',x[60])
    matrix={}
    for r in collect(['archive','p14s','ct14s','p14m']):
        q=r['task']
        if q['key']==key and q['model']=='ltx':
            assert q['arm'] in ('image','full') and q['seed'] in [11,23,47] and q['part']=='paired'
            path=ROOT/r['raw']
            assert sha(path)==r['sha']
            a=decode(path,'ltx',True)
            name=q['arm']+str(q['seed'])
            img(name,a[60])
            values=r['source']['10']['late']
            vv=site_metrics(a,q)['10']['late']
            assert vv==values
            matrix[name]=dict(id=uid(q),sha=r['sha'],scores=values['scores'],hit=values['largest'],prompt=q['prompt'])
            print(name,values['largest'],*[round(m,2) for m in values['scores']])
    assert len(matrix)==6 and len({r['prompt'] for r in matrix.values()})==1
    focus=[r for r in rows if r['key']==key]
    assert len(focus)==3
    data=dict(case=key,photo='potato',sites=SITES['potato'],crop=crop,frame=60,summary=focus,video=matrix,
         locks=LOCK,code=sha(Path(__file__)),images={p.name:sha(p) for p in sorted(dest.glob('*.png'))})
    save(dest/'receipt.json',data)
    for r in rows:
        if r['covered']>0:
            print(r['key'],r['site'],r['food_count'],r['tool_count'],r['n'],round(r['covered'],4))
if __name__=='__main__':
    export(P/'article/assets'/sys.argv[1])
