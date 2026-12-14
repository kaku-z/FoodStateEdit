"""Export native RGB samples for paper figures. Images are diagnostic crops only."""
from paper_effects14 import *
from PIL import Image

def png(a,path):
    assert a.dtype==np.uint8 and a.shape[-1]==3 and not path.exists()
    with path.open('xb') as f:
        Image.fromarray(a).save(f,format='PNG')

def control(p):
    assert sha(p/'control.npz')==read(p/'complete.json')['control_sha256']
    with np.load(p/'control.npz',allow_pickle=False) as z:
        return np.bitwise_xor.accumulate(z['xor'],axis=0)

def overview(dest):
    dest.mkdir(parents=True)
    case=T/'three_clicks'
    d=read(case/'show/motion2/data.json')
    assert [u['id'] for u in d]==CHOICE
    rows=collect(['archive'])
    meta=[]
    first=None
    for i,q in enumerate(d):
        k=q['id']
        src=case/k/'motion'
        inputs=control(src)
        if i==0:
            first=inputs[0]
            png(first[70:450,245:625],dest/'input.png')
        assert np.array_equal(inputs[0],first)
        rec,=[r for r in rows if r['task']['part']=='choice' and r['task']['key']==k]
        task=rec['task']
        assert task['prompt']==LINE and task['arm']=='click' and task['seed']==11 and task['model']=='ltx'
        p=ROOT/rec['raw']
        assert sha(p)==rec['sha']
        movie=decode(p,'ltx',False)
        png(movie[60,84:540,294:750],dest/(k+'.png'))
        ratios=[1-f['unrevealed']/q['pixels'] for f in q['t']]
        reveal=ratios.index(1.)
        assert len(ratios)==65
        meta.append(dict(case=k,photo_site=q['xy'],frame=60,input_pixels=q['pixels'],origin=rec['sha'],
                crop_640=[245,70,625,450],lift=[a['height'] for a in q['t']],centroid=q['centroid'],
                fraction=ratios,clear=reveal))
        if i==0:
            for f in [30,38,45]:
                view=np.asarray(Image.open(case/f'show/motion2/{k}/{f}.jpg').convert('RGB'))
                assert view.shape[1]==4*view.shape[0]
                view=view[:,:view.shape[1]//3]
                assert view.shape==(480,640,3)
                png(view[126:426,220:620],dest/f'geom{f}.png')
                png(inputs[f,126:426,220:620],dest/f'rgb{f}.png')
    for key in ACTIONS[:6]:
        a=control(T/'coupled1'/key)
        png(a[0],dest/(key+'.png'))
    save(dest/'meta.json',dict(mechanism=meta,disk=SITES,archive=LOCK))

if __name__=='__main__':
    cv2.setNumThreads(1)
    assert __debug__ and sys.argv[2].isalnum()
    d=P/'article/assets'/sys.argv[2]
    if sys.argv[1]=='intro':
        overview(d)
    else:
        raise AssertionError(sys.argv[1])
