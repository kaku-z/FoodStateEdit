"""Separate color deviation in an isolated VAE round trip and a full VACE sample."""
from measure_pickup_transport import OUT,KEYS,video,np,cv2,read,save,load,sha,sys
import csv


def load_control(k,arm):
    d=OUT/arm/'conditions'/k
    if arm=='transfer':
        clip=np.load(d/'layout.npy',allow_pickle=False)
    else:
        clip=np.bitwise_xor.accumulate(load(d/'frames.npz')['xor'],axis=0)
    if arm=='scale640':
        parent=OUT/'transfer/conditions'/k
        assert read(d/'condition.json')['source_layout_sha256']==sha(parent/'layout.npy')
        labels=np.stack([cv2.resize(x,(640,480),interpolation=cv2.INTER_NEAREST_EXACT)
                         for x in load(parent/'layers.npz')['labels']])
    else:
        labels=load(d/'layers.npz')['labels']
    assert clip.shape[:3]==labels.shape
    return clip,labels


def difference(a,b,label):
    # Report actual Lab chromaticity displacement; includes registration error.
    H,W=a.shape[:2]
    first=cv2.cvtColor(a,cv2.COLOR_RGB2Lab).astype(float)
    second=cv2.cvtColor(b,cv2.COLOR_RGB2Lab).astype(float)
    mask=(label==2)
    expansion=round(W/64)
    ring=cv2.dilate(mask.astype('uint8'),np.ones((2*expansion+1,)*2,np.uint8))>0
    ring&=label==0
    visible=label==1
    assert min(mask.sum(),ring.sum(),visible.sum())>0
    dist=np.linalg.norm(first[:,:,1:]-second[:,:,1:],axis=2)
    return dict(tool_ab=float(dist[mask].mean()),surround_ab=float(dist[ring].mean()),
                food_ab=float(dist[visible].mean()),tool_luma=float(np.abs((first-second)[mask,0]).mean()))


def compare(dest,settings):
    dest.mkdir()
    rows=[];stats=[]
    for control,arm in settings:
        for k in KEYS:
            frames,labels=load_control(k,control)
            d=OUT/'codec'/control
            p=d/(k+'.npz')
            meta=next(r for r in read(d/'stats.json') if r['key']==k)
            assert sha(p)==meta['sha256']
            codec=load(p)
            ids=codec['indices']
            n=len(frames)
            assert len(ids)==len(codec['rgb']) and ids[-1]==n-1
            for name,variant in [('codec',codec['rgb']),('11',video(arm,k,11)[ids]),('23',video(arm,k,23)[ids])]:
                group=[]
                for i,t in enumerate(ids):
                    fi=int(t*32//(n-1))
                    if fi==0:
                        continue
                    q=dict(case=k,arm=arm,path=name,frame=int(t),equiv_12=fi,
                           **difference(frames[t],variant[i],labels[t]))
                    group.append(q)
                    rows.append(q)
                x=[v for v in group if 19<=v['equiv_12']<=25]
                peak=max(x,key=lambda z:z['tool_ab'])
                r=dict(case=k,arm=arm,path=name,peak_at=peak['equiv_12'],peak_tool_ab=peak['tool_ab'],
                       **{field:float(np.mean([v[field] for v in x])) for field in ('tool_ab','food_ab','surround_ab')})
                stats.append(r)
                print(arm,k.split('_')[0],name,'mean tool, near, load',*[round(r[j],2) for j in ('tool_ab','surround_ab','food_ab')],flush=True)
    save(dest/'color.json',dict(values=rows,summaries=stats))
    with (dest/'summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)


if __name__=='__main__':
    assert __debug__
    compare(OUT/sys.argv[1],[p.split('=') for p in sys.argv[2:]])
