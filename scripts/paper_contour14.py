"""Do changes in the projected food surface reach the output? Paired, development-only measurements."""
from paper_effects14 import *
from paper_pack14 import control_path

PROTOCOL='fba9bc7f3d107583ff63e014abf0bf4abc5a28e8f96ff1ccef89c464fa5bbaa0'
SOURCE={'ltx':['archive','p14m','p14f'],'vace':['archive','p14v','p14w']}
ARMS=('flat','full')
FRAMES=tuple(range(30,65))
DEST=P/'surface'

def controls(k):
    assert k in ACTIONS
    for a,groups in zip(ARMS,[['p14f','p14w'],['p14m','p14v']],strict=True):
        path=control_path(a,k)/'control.npz'
        digest=sha(path)
        for g in groups:
            r=read(P/g/'protocol.json')['assets']['ltx_carry_input/'+k+'|'+a]
            assert r['control_sha256']==digest and ROOT/r['control_path']==path
        with np.load(path,allow_pickle=False) as z:
            video=np.bitwise_xor.accumulate(z['xor'],axis=0)
            lab=z['labels']
        assert lab.shape==(65,480,640) and video.shape==lab.shape+(3,) and video.dtype==lab.dtype==np.uint8
        assert np.all((lab==1).sum(axis=(1,2))>0)
        yield video,lab,digest

def book(model):
    selected=[r for r in collect(SOURCE[model]) if r['task']['model']==model and r['task']['arm'] in ARMS]
    out={(r['task']['key'],r['task']['seed'],r['task']['arm']):r for r in selected}
    assert len(out)==len(selected)==len(SETS[model])*20
    for k in ACTIONS:
        for s in SETS[model]:
            p,q=[out[k,s,a]['task'] for a in ARMS]
            assert p['photo_path']==q['photo_path'] and p['prompt']==q['prompt'] and p['control']=='flat' and q['control']=='full'
    return out

def border(m):
    z=m.astype(np.uint8)
    strip=m & (cv2.erode(z,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)),borderType=cv2.BORDER_CONSTANT,borderValue=0)==0)
    assert strip.any()
    return strip

def gradient(im):
    y=im.astype(np.float32)
    l=.299*y[:,:,0]+.587*y[:,:,1]+.114*y[:,:,2]
    mode=cv2.BORDER_REFLECT_101
    blur=cv2.GaussianBlur(l,(7,7),1.,borderType=mode)
    x,y=[cv2.Sobel(blur,cv2.CV_32F,i,1-i,ksize=3,scale=.125,borderType=mode) for i in (1,0)]
    return cv2.magnitude(x,y)

def contrast(im,flat,solid):
    return float(im[solid].mean(dtype=np.float64)-im[flat].mean(dtype=np.float64))

def compare(model,k,src,videos,seed):
    (p,lp,hp),(q,lq,hq)=src
    x,y=videos
    f0=gradient(y[0])-gradient(x[0])
    frames=[]
    for t in FRAMES:
        a,b=lp[t]==1,lq[t]==1
        r,s=border(a),border(b)
        e=gradient(x[t]);f=gradient(y[t])
        ps=contrast(e,s,r)
        sq=contrast(f,r,s)
        g=.5*(ps+sq)
        assert abs(g-.5*contrast(f.astype(np.float64)-e,r,s))<1e-8
        z=a^b
        c=q[t,z].astype(np.float64)-p[t,z]
        u=y[t,z].astype(np.float64)-x[t,z]
        frames.append(dict(model=model,key=k,seed=seed,frame=t,flat_px=int(a.sum()),solid_px=int(b.sum()),
                     xor_px=int(z.sum()),edge_flat=ps,edge_solid=sq,G=g,
                     G0=.5*contrast(f0,r,s),G_plan=.5*contrast(gradient(q[t])-gradient(p[t]),r,s),
                     plan_sq=float((c*c).sum()),out_sq=float((u*u).sum()),dot=float((c*u).sum())))
    area,cc,yy,dot=[sum(a[m] for a in frames) for m in ('xor_px','plan_sq','out_sq','dot')]
    assert cc>0 and area>0 and yy>=0 and len(frames)==35
    r=2*dot/(cc+yy)
    assert abs(r)<=1+1e-8
    report=dict(model=model,key=k,seed=seed,photo=k.split('_')[0],
               **{m:float(np.mean([a[m] for a in frames])) for m in ('G','G0','G_plan','edge_flat','edge_solid','xor_px')},
               R=r,plan_rms=(cc/(3*area))**.5,out_rms=(yy/(3*area))**.5,flat_sha=hp,solid_sha=hq)
    return report,frames

def run(model,out):
    assert __debug__ and sha(ROOT/'docs/PICKUP_CONTOUR_RESPONSE_20261214.md')==PROTOCOL
    assert not out.exists()
    rec=book(model)
    meta=[];detail=[]
    for k in ACTIONS:
        src=list(controls(k))
        (p,lp,_),(q,lq,_)=src
        assert np.array_equal(p[:29],q[:29]) and np.array_equal(lp[:29],lq[:29]),k
        for s in SETS[model]:
            rgb=[]
            for a in ARMS:
                clip=rec[k,s,a]
                fp=ROOT/clip['raw']
                assert sha(fp)==clip['sha']
                rgb.append(decode(fp,model))
            row,trace=compare(model,k,src,rgb,s)
            row.update({a+'_raw':rec[k,s,a]['sha'] for a in ARMS})
            meta.append(row);detail.extend(trace)
            print(k,s,'edge %+.3f, rgb %+.3f, pixels %.1f'%(row['G'],row['R'],row['xor_px']),flush=True)
    assert len(meta)==len(SETS[model])*10 and len(detail)==35*len(meta)
    rows=[]
    for m in ['G','G0','G_plan','R','edge_flat','edge_solid','xor_px','plan_rms','out_rms']:
        stats,actions,photos=estimate([(r['photo'],r['key'],r[m]) for r in meta])
        assert stats['photos']==6 and stats['actions']==10
        rows.append(dict(model=model,measure=m,**stats,**actions,**photos))
        print(m,*(round(stats[a],4) for a in ['photo_mean','interval025','interval975','positive_rows']),flush=True)
    out.mkdir(parents=True)
    dumpcsv(out/'clips.csv',meta)
    dumpcsv(out/'frames.csv',detail)
    dumpcsv(out/'statistics.csv',rows)
    save(out/'complete.json',dict(model=model,plan=PROTOCOL,script=sha(Path(__file__)),files={f.name:sha(f) for f in out.glob('*.csv')}))

if __name__=='__main__':
    cv2.setNumThreads(1)
    _,m,tag=sys.argv
    assert tag.isalnum() and m in SOURCE
    run(m,DEST/tag)
