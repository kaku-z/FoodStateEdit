"""Three selections using the original, unmodified point queries. Display crops only."""
from paper_observations14 import *
from PIL import Image
import csv

def run(tag):
    cv2.setNumThreads(1)
    out=P/'article/assets'/tag
    out.mkdir()
    refs=read(P/'observer/rays1/complete.json')['positions']
    datum=read(P/'ct14q/finished.json')
    ltx=read(P/'ct14s/finished.json')
    chosen=[x for x in ltx if x['task']['arm']=='locate3d' and x['task']['model']=='ltx']
    assert len(chosen)==9
    facts=[]
    for i,key in enumerate(CHOICE):
        sig='motion_'+key
        [a]=[t for t in datum if t['task']['id']==sig]
        mask=slice(9*i,9*(i+1))
        assert a['task']['disk']==i
        d=P/'observer/rays1'/(sig+'.npz')
        assert sha(d)==refs[sig]
        with np.load(d,allow_pickle=False) as z:
            hit,active,xy=z['uv'],z['active'],z['xy']
        assert active.shape==(65,9) and hit.shape==(65,9,2)
        center=np.rint(hit.mean(1)).astype(int)
        origins=center-[72,53]
        assert (origins>=0).all() and (origins+[144,106]<=[640,480]).all()
        f=P/a['raw']
        assert sha(f)==a['raw_sha256']
        with np.load(f,allow_pickle=False) as z:
            rgb=np.bitwise_xor.accumulate(z['xor'],0)
        assert rgb.shape==(65,480,640,3)
        samples=sorted([t for t in chosen if t['task']['key']==key],key=lambda t:t['task']['seed'])
        assert [t['task']['seed'] for t in samples]==[11,23,47]
        records={}
        frames=(20,22,23,24,41,60)
        for tag0,t in zip(['control','11','23','47'],[a]+samples,strict=True):
            track=(P/'ct14q' if tag0=='control' else P/'ct14s')/t['file']
            assert sha(track)==t['sha']
            with np.load(track,allow_pickle=False) as z:
                assert np.array_equal(z['xy'][mask],xy)
                points,vis=z['tracks'][:,mask],z['visible'][:,mask]
            assert points.shape==(65,9,2) and vis.shape==(65,9)
            if tag0!='control':
                file=P/t['raw']
                assert sha(file)==t['raw_sha256']
                rgb=decode(file,'ltx')
            m=vis.sum(1)
            last=int(np.nonzero(m)[0][-1])
            print(key,tag0,last,int(m[55:].sum()),flush=True)
            records[tag0]=dict(visible=m.tolist(),video_sha256=t['raw_sha256'],observations_sha256=t['sha'])
            if key=='lower_left' and tag0 in ('control','11'):
                for j in frames:
                    x,y=origins[j]
                    pic=rgb[j,y:y+106,x:x+144]
                    assert pic.shape==(106,144,3)
                    Image.fromarray(pic).save(out/(tag0+'_%02d.png'%j))
        facts.append(dict(key=key,centers=center.tolist(),projected=active.sum(1).tolist(),rays_sha256=sha(d),query=records,
                     hits={j:(hit[j,active[j]]-origins[j]).tolist() for j in frames}))
    with (out/'observations.json').open('x') as f:
        json.dump(facts,f,ensure_ascii=False,allow_nan=False)
    with (out/'visibility.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['target','frame','geometric_control','track_control','track_11','track_23','track_47'])
        for x in facts:
            for t in range(65):
                w.writerow([x['key'],t,x['projected'][t]]+[x['query'][q]['visible'][t] for q in ['control','11','23','47']])

if __name__=='__main__':
    assert len(sys.argv)==2 and __debug__
    run(sys.argv[1])
