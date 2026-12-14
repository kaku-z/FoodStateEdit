"""Restrict the four timing landmarks to those inside the working image.
The center and the grip still have their fixed spatial boundary conditions.
Run: python paper_inframe14.py inputs1/rays.json cert1/certificates.json new_directory
"""
from paper_screen_bound14 import gram,image,cones,write_csv
from pathlib import Path
from hashlib import sha256
from scipy.optimize import nnls
import sys,json,numpy as np

def bound(item,point,length,original):
    t=np.array([2.,5.,10.,14.])/length
    L=np.linalg.cholesky(gram(t))
    K=np.array(item['calibration'])
    x0,x1=np.asarray(item['begin_end'])[:,point]
    uv=image(np.asarray(item['marks'])[:,point],K)
    assert np.array_equal(uv,original['targets'])
    inside=((uv>=0)&(uv<[640,480])).all(axis=1)
    if point==0:
        assert inside.all()
    b=(x0+(t**3*(10-15*t+6*t*t))[:,None]*(x1-x0)).ravel()
    w=np.linalg.solve(L,b)
    cost=720.*np.sum((x1-x0)**2)
    budget=item['old_energy'][point]*(length/30)**6
    assert 0<cost<budget
    rows=[]
    for prior in original['readings']:
        eps=prior['px']
        A=cones(uv,K,eps)[np.repeat(inside,4)]
        assert A.shape==(4*inside.sum(),12)
        U=A@L
        # With no internal constraints the endpoint quintic is the exact minimizer.
        lam=nnls(U.T,-w,maxiter=2048)[0] if A.shape[0] else np.zeros(0)
        v=U.T@lam
        sol=b+L@v
        slack=A@sol
        primal=cost+np.dot(v,v)
        dual=cost-2*np.dot(lam,A@b)-np.dot(v,v)
        ratio=float(np.sqrt(dual/budget))
        coords=image(sol.reshape(4,3),K)
        assert np.isfinite(ratio) and abs(primal-dual)<1.e-7*max(1.,primal)
        assert np.all(lam>=0.) and np.all(slack>=-1.e-9) and np.all(abs(slack*lam)<1.e-7*max(1.,primal))
        assert np.all(abs((coords-uv)[inside])<=eps+1.e-7)
        assert ratio<=prior['ratio']+1.e-7
        if inside.all():
            assert abs(ratio-prior['ratio'])<1.e-7
        rows.append(dict(eps=eps,primal=primal,dual=dual,ratio=ratio,coordinates=coords.tolist(),coefficients=lam.tolist()))
    return dict(track=original['track'],selected=inside.tolist(),grid=rows)

def run(file,ref,dest):
    assert __debug__ and not dest.exists()
    assert sha256(file.read_bytes()).hexdigest()=='75bb15224dcb5a6a7603b12734ac8d2ff8ce2adab0bf60872d2b276d86da2792'
    data=json.loads(file.read_text('utf8'))
    prior=json.loads(ref.read_text('utf8'))
    assert sha256(Path(__file__).with_name('paper_screen_bound14.py').read_bytes()).hexdigest()==prior['program']
    index={(r['key'],r['intervals'],r['track']):r for r in prior['solutions']}
    assert len(index)==32
    rows=[];dual=[];summary=[]
    for length in (36,32):
        for item in data['records']:
            key=item['key']
            entry=[bound(item,i,length,index.pop((key,length,n))) for i,n in enumerate(('center','grip'))]
            fields={'tol'+str(int(a['eps'])):max(a['ratio'],b['ratio']) for a,b in zip(entry[0]['grid'],entry[1]['grid'],strict=True)}
            rows.append(dict(key=key,intervals=length,center=4,grip=sum(entry[1]['selected']),**fields))
            dual.append(dict(key=key,intervals=length,certificate=entry))
        block=[r for r in rows if r['intervals']==length]
        assert sum(r['center'] for r in block)==32 and sum(r['grip'] for r in block)==13
        for f in fields:
            q=np.array([r[f] for r in block])
            summary.append(dict(intervals=length,test=f,median=float(np.median(q)),above=int(sum(q>1)),n=8))
            print(length,f,'median %.4f'%np.median(q),'over budget',sum(q>1),[r['key'] for r in block if r[f]>1])
    assert len(rows)==16 and not index
    dest.mkdir()
    write_csv(dest/'inframe.csv',rows)
    write_csv(dest/'summary.csv',summary)
    with (dest/'inframe.json').open('x',encoding='utf8') as f:
        json.dump(dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),prior=sha256(ref.read_bytes()).hexdigest(),paths=dual),f,indent=2,allow_nan=False)
if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
