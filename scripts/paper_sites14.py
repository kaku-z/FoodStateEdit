from paper_observations14 import *
v,u=np.mgrid[:480,:640]
measure={}
for k in ACTIONS+CHOICE:
 target= k.split('_')[0] if k in ACTIONS else 'broccoli'
 z=(T/'coupled1'/k if k in ACTIONS else T/'three_clicks'/k/'motion')/'control.npz'
 cfg=read(z.parent/'complete.json')
 assert sha(z)==cfg['control_sha256']
 i=0 if k in ACTIONS else CHOICE.index(k)
 m=np.load(z)['labels'][0]==1
 a={str(r):[float(m[(v-y)**2+(u-x)**2<=r**2].mean()) for x,y in SITES[target]] for r in [6,10,14]}
 n=[int(m[y-5:y+6:5,x-5:x+6:5].sum()) for x,y in SITES[target]]
 assert a['10'][i]==1 and sum(a['10'])==1 and sum(n)==n[i]==9
 measure[k]=dict(slot=i,photo=target,sha=sha(z),source=z.relative_to(ROOT).as_posix(),radius=float(np.sqrt(m.sum()/np.pi)),query_overlap=n,disks=a)
print('r14',[(k,d['disks']['14']) for k,d in measure.items() if d['disks']['14'][d['slot']]<1])
assert len(measure)==13 and spec()['positions']==CHOICE
save(P/'disk_audit.json',dict(lock=LOCK,note='f0 instrument audit. Disk centers and radii were fixed before the new videos. No change to reporting or queries.',cases=measure))
