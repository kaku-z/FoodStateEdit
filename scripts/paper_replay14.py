"""Recompute first-site change and visible displacement from the distributed MP4 and NPZ files.

One argument: a new directory for CSV output. No generator, GPU, network or lab paths required.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import csv
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SHAPE = {'ltx': (65,576,768), 'ltxstock': (65,576,768), 'vace': (65,480,640),
         'wan22': (65,480,640), 'h3ref': (124,768,1024), 'h3fl': (124,768,1024)}
SITES = {
    'potato': [[444,363],[421,323],[505,339]],
    'broccoli': [[338,308],[459,164],[423,296]],
    'pineapple': [[431,167],[449,104],[496,166]],
    'roast': [[525,372],[383,275],[494,139]],
    'chicken': [[244,269],[358,240],[315,104]],
    'sausage': [[406,82],[341,46],[363,119]],
}
y,x = np.mgrid[-10:11,-10:11]
DY,DX = y[x*x+y*y<=100], x[x*x+y*y<=100]
DRAW = np.asarray(list(product(range(6),repeat=6)))
assert __debug__ and DRAW.shape==(46656,6) and len(DX)==317


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def measure(path,track,model,photo,site):
    n,h,w=SHAPE[model]
    times=np.rint(np.linspace(0,n-1,65)).astype(int)
    keep={0,*times[55:]}
    sites=np.asarray(SITES[photo])
    col,row=sites[:,0,None]+DX,sites[:,1,None]+DY
    v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert v.isOpened() and v.get(cv2.CAP_PROP_FRAME_COUNT)==n and v.get(cv2.CAP_PROP_FPS)==24, path
    signal=[]
    for t in range(n):
        ok,im=v.read()
        assert ok and im.shape==(h,w,3) and im.dtype==np.uint8,(path,t)
        if t in keep:
            im=cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA)
            signal.append(im[row,col].astype(np.int16))
    assert not v.read()[0] and len(signal)==11
    v.release()
    d=np.abs(np.asarray(signal[1:])-signal[0]).mean(axis=(0,2,3))

    with np.load(track,allow_pickle=False) as z:
        xy,pos,vis=z['xy'],z['tracks'],z['visible']
    assert xy.shape==(75,2) and pos.shape==(65,75,2) and vis.shape==(65,75)
    assert xy.dtype==pos.dtype==np.float32 and vis.dtype==np.bool_ and np.isfinite(pos).all()
    assert np.max(np.abs(pos[0]-xy))<0.001 and vis[0].all()
    offsets=np.asarray(list(product((-5,0,5),repeat=2)))
    assert np.array_equal(xy[[4,13,22]],sites)
    for origin,grid in zip(sites,xy[:27].reshape(3,9,2),strict=True):
        assert set(map(tuple,grid-origin))==set(map(tuple,offsets))
    seen=vis[55:,:27].reshape(10,3,9)
    dist=np.linalg.norm(pos[55:,:27].astype(float)-xy[:27],axis=-1).reshape(10,3,9)
    m=(dist*seen).sum(axis=(0,2))/90
    values={}
    for f,a in [('d',d),('m',m)]:
        values.update({f+'_site'+str(j):float(a[j]) for j in range(3)})
        if site=='':
            values[f]=values[f+'_first']=''
        else:
            i=int(site)
            others=np.delete(a,i)
            values[f]=float(a[i]-others.mean())
            values[f+'_first']=int(a[i]>max(others))
    values['t_visible']='' if site=='' else float(seen[:,int(site)].mean())
    return values


def by_photo(entries):
    # Within each source photograph, weight each distinct action equally.
    actions=defaultdict(list)
    for (photo,key,seed),value in entries.items():
        actions[photo,key].append(value)
    assert len(actions)==10
    photos=defaultdict(list)
    for (photo,key),a in actions.items():
        photos[photo].append(np.mean(a))
    assert set(photos)==set(SITES)
    return np.asarray([np.mean(photos[p]) for p in SITES])


def primary(rows,models):
    levels=[]
    effects=[]
    for model in models:
        data={}
        n=30 if model=='ltx' else 20
        for arm in ['image','flat','full']:
            a=[r for r in rows if (r['part'],r['model'],r['arm'])==('paired',model,arm)]
            group={(r['photo'],r['key'],r['seed']):r for r in a}
            assert len(group)==len(a)==n
            data[arm]=group
            fields={k:float(by_photo({i:r[k] for i,r in group.items()}).mean()) for k in ['d','m','t_visible']}
            levels.append(dict(model=model,arm=arm,n=n,d_first_count=sum(r['d_first'] for r in a),
                               m_first_count=sum(r['m_first'] for r in a),**fields))
        for a,b in [('full','image'),('full','flat'),('flat','image')]:
            assert data[a].keys()==data[b].keys()
            for field in ['d','m']:
                values=by_photo({i:r[field]-data[b][i][field] for i,r in data[a].items()})
                lo,hi=np.percentile(values[DRAW].mean(1),[2.5,97.5])
                effects.append(dict(model=model,a=a,b=b,metric=field,photo_mean=values.mean(),
                                    interval025=lo,interval975=hi,positive_photos=int(sum(values>0))))
    return levels,effects


def check(actual,reported,keys):
    expected={tuple(r[k] for k in keys):r for r in reported}
    assert len(expected)==len(reported)==len(actual)
    for row in actual:
        i=tuple(row[k] for k in keys)
        target=expected.pop(i)
        for k,x in row.items():
            if k in keys:
                continue
            if x=='':
                assert target[k]=='',(i,k)
            else:
                assert abs(float(x)-float(target[k]))<1e-7,(i,k,x,target[k])
    assert not expected


def main(dest):
    cv2.setNumThreads(1)
    requests=read(HERE/'manifest.csv')
    assert len(requests)==len({r['id'] for r in requests})==406
    assert len(list((HERE.parent/'streams').glob('*.mp4')))==406
    assert len(list((HERE/'tracks').glob('*.npz')))==406
    dest.mkdir()
    rows=[]
    for j,r in enumerate(requests,1):
        name=r['id']
        assert name.replace('_','').isalnum() and (r['arm']=='neutral')==(r['site']=='')
        path=HERE.parent/'streams'/(name+'.mp4')
        track=HERE/'tracks'/(name+'.npz')
        assert digest(path)==r['sha256'] and digest(track)==r['track_sha256'],name
        out=measure(path,track,r['model'],r['photo'],r['site'])
        rows.append({**{k:r[k] for k in ('id','model','part','arm','key','photo','seed','site')},**out})
        if j%50==0:
            print('decoded',j,flush=True)
    levels,effects=primary(rows,['ltx','vace'])
    write(dest/'clips.csv',rows)
    write(dest/'levels.csv',levels)
    write(dest/'effects.csv',effects)
    check(rows,read(HERE/'expected_clips.csv'),['id','model','part','arm','key','photo','seed','site'])
    check(levels,read(HERE/'expected_levels.csv'),['model','arm'])
    check(effects,read(HERE/'expected_effects.csv'),['model','a','b','metric'])
    for s in levels:
        print('%-5s %-6s RGB %2d/%d    motion %2d/%d    D %+.2f    M %+.2f'%
              (s['model'],s['arm'],s['d_first_count'],s['n'],s['m_first_count'],s['n'],s['d'],s['m']))
    print('Matched 406 clip records and 12 primary paired contrasts. No identity or naturalness labels.')


if __name__=='__main__':
    assert len(sys.argv)==2,'Supply one NEW directory for the output. Do not use Python -O.'
    main(Path(sys.argv[1]))
