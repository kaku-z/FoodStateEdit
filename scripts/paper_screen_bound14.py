"""Minimum jerk subject to perspective pixel boxes. Standalone replay: python paper_screen_bound14.py rays.json new_directory"""
from pathlib import Path
from hashlib import sha256
from scipy.optimize import nnls,brentq
from scipy.linalg import block_diag
import csv,json,numpy as np,sys,scipy

def gram(t):
    a=np.minimum.outer(t,t)
    h=np.maximum.outer(t,t)-a
    k=np.arange(3)
    m=t[:,None]**(k+3)/((k+1)*(k+2)*(k+3))
    G=a**5/20+h*a**4/8+h**2*a**3/12-m@np.linalg.solve(1/(1+k[:,None]+k),m.T)
    assert np.allclose(G.diagonal(),(t*(1-t))**5/20,rtol=1e-9,atol=0)
    assert np.linalg.eigvalsh(G).min()>0
    return np.kron(G,np.eye(3))

def image(x,K):
    p=x@K.T
    assert np.min(p[:,2])>0
    return p[:,:2]/p[:,2:]

def cones(uv,K,eps):
    assert eps>=0
    # The rows index lower/upper u,v inequalities. Normalize each row for the dual solve.
    p=K[:2]-uv[:,:,None]*K[2]
    blocks=np.concatenate((p+eps*K[2],-p+eps*K[2]),axis=1)
    A=block_diag(*blocks)
    return A/np.linalg.norm(A,axis=1,keepdims=True)

def problem(item,which,length):
    t=np.array([2.,5.,10.,14.])/length
    G=gram(t)
    L=np.linalg.cholesky(G)
    K=np.asarray(item['calibration'])
    x0,x1=np.asarray(item['begin_end'])[:,which]
    E0=720.*np.sum((x1-x0)**2)
    budget=item['old_energy'][which]*(length/30)**6
    assert 0<E0<budget
    b=(x0+(t**3*(10-15*t+6*t*t))[:,None]*(x1-x0)).reshape(-1)
    w=np.linalg.solve(L,b)
    q=np.asarray(item['marks'])[:,which]
    uv=image(q,K)
    fixed=E0+np.sum(np.linalg.solve(L,q.ravel()-b)**2)
    assert abs(np.sqrt(fixed/budget)-item['prior'][str(length)]['fit'][which])<1.e-8
    R=np.linalg.solve(K,np.c_[uv,np.ones(4)].T).T
    D=block_diag(*(r[:,None] for r in R))
    P=np.linalg.solve(L,D)
    z=np.linalg.solve(P.T@P,P.T@w)
    assert z.min()>0
    ray=D@z
    free=E0+np.sum(np.linalg.solve(L,ray-b)**2)
    assert free<=fixed+1e-7 and np.max(abs(image(ray.reshape(4,3),K)-uv))<1e-8
    def cert(eps):
        A=cones(uv,K,eps)
        U=A@L
        l,res=nnls(U.T,-w,maxiter=2048)
        n=A.T@l
        v=U.T@l
        y=b+L@v
        gap=A@y
        primal=E0+np.dot(v,v)
        dual=E0-2*(n@b)-np.dot(v,v)
        pix=image(y.reshape(4,3),K)-uv
        err=float(np.max(abs(pix)))
        scale=max(1.,primal)
        assert np.all(np.isfinite(l)) and min(l)>=0
        assert err<=eps+1.e-7 and gap.min()>-1.e-9,(item['key'],eps,err,gap.min())
        assert abs(primal-dual)<1.e-7*scale and np.max(abs(gap*l))<1.e-7*scale
        assert abs((res**2+np.dot(v,v))-np.dot(w,w))<1.e-7*np.dot(w,w)
        if eps==0.:
            assert abs(primal-free)<1.e-7*scale and np.max(abs(y-ray))<1.e-8
        return dict(px=float(eps),ratio=float(np.sqrt(dual/budget)),primal=float(primal),dual=float(dual),
                    gap=float(abs(primal-dual)),screen_max=err,point=y.reshape(4,3).tolist(),multipliers=l.tolist())
    points=[cert(e) for e in (0.,1.,2.,5.,10.)]
    assert np.max(np.diff([p['ratio'] for p in points]))<1e-7
    if free<=budget:
        eps=0.
    else:
        upper=float(np.max(abs(image(b.reshape(4,3),K)-uv)))+1.
        eps=brentq(lambda d:cert(d)['ratio']-1.,0.,upper,xtol=1.e-7)
    tight=cert(eps)
    assert (eps==0. and tight['ratio']<=1.+1.e-7) or abs(tight['ratio']-1.)<1.e-6
    return dict(key=item['key'],track=['center','grip'][which],intervals=length,
        radius=item['radius'],budget=float(budget),fixed=float(np.sqrt(fixed/budget)),
        endpoints=float(np.sqrt(E0/budget)),targets=uv.tolist(),readings=points,critical=tight)

def write_csv(p,rows):
    with p.open('x',newline='',encoding='utf-8-sig') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)

def solve(src,dest):
    assert __debug__ and not dest.exists()
    data=json.loads(src.read_text('utf8'))
    assert data['landmarks']==[2,5,10,14] and len(data['records'])==8
    assert sha256(src.read_bytes()).hexdigest()=='75bb15224dcb5a6a7603b12734ac8d2ff8ce2adab0bf60872d2b276d86da2792'
    solutions=[];table=[];joint=[]
    for length in (36,32):
        for item in data['records']:
            pair=[]
            for i in range(2):
                r=problem(item,i,length)
                solutions.append(r)
                vals={'tol'+str(int(x['px'])):x['ratio'] for x in r['readings']}
                row=dict(key=item['key'],track=r['track'],intervals=length,fixed=r['fixed'],**vals,
                     threshold=r['critical']['px'],fraction=r['critical']['px']/r['radius'])
                table.append(row)
                pair.append(row)
            joint.append(dict(key=item['key'],intervals=length,**{k:max(a[k] for a in pair)
               for k in ('fixed',*vals,'threshold','fraction')}))
            print(item['key'],length,*('%.3f'%joint[-1][k] for k in ('fixed','tol0','tol2','tol5','threshold')),flush=True)
    assert len(solutions)==len(table)==32 and len(joint)==16
    dest.mkdir()
    write_csv(dest/'points.csv',table)
    write_csv(dest/'actions.csv',joint)
    obj=dict(numpy=np.__version__,scipy=scipy.__version__,program=sha256(Path(__file__).read_bytes()).hexdigest(),solutions=solutions)
    with (dest/'certificates.json').open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
    print('max absolute gap',max(t['gap'] for r in solutions for t in [*r['readings'],r['critical']]))
if __name__=='__main__':
    assert len(sys.argv)==3
    solve(Path(sys.argv[1]),Path(sys.argv[2]))
