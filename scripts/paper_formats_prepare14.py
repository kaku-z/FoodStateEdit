"""CPU-only additional VACE inputs, derived from the exact full arm of the main study."""
from pathlib import Path
from hashlib import sha256
import os,json,shutil
import cv2
import numpy as np
from PIL import Image
from run_icip_paired_vace import write,sha
R=Path(__file__).resolve().parent
LOCK='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
assert __debug__ and R==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
assert Path(os.environ['TMPDIR']).resolve()==R/'runtime_cache/tmp' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha(R/'p14v/lock.json')==LOCK
assert sha(R/'PICKUP_VACE_INPUTS_20261214.md')=='68b4b476d8a7ba3cb436eea90afc70238ee9eae1f82b85af3d6b89b29ebd819d'
assert sha(R/'p14v/protocol.json')=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
sdk=R.parents[1]/'VACE/vace/annotators'
digests={'gray':'059f467e3d623668cd59608267778a502ddcf0672eccfc1476e16d8d0e88b32f',
        'layout':'c3e4a2e81c1ede20bae5f13ca8fc6a7bd29826692579761412ae41d67071cf60',
        'utils':'95193abcd36597f97882f6c5d4c281f89e89a84105d8efb079d17af0c0aa4727',
        'inpainting':'82ffee6d473eb4321f71e36d8c54bb459d47eff578ebc3bcc6c7e99b6484974f'}
for stem,digest in digests.items():
    path=R/'picture14'/(stem+'.py')
    assert path.resolve()==sdk/path.name and sha(path)==digest
from picture14.gray import GrayVideoAnnotator
from picture14.layout import LayoutTrackAnnotator
cv2.setNumThreads(1)
gray=GrayVideoAnnotator({})
line=LayoutTrackAnnotator({'USE_AUG':False,'INPAINTING':{'MODE':'mask','USE_AUG':False,'RETURN_FRAME':False}})
assert line.color_dict['default']==(0,0,0)
out=R/'p14x'
out.mkdir()
data=R/'p14x_inputs'
data.mkdir()
shutil.copyfile(R/'p14v/lock.json',out/'lock.json')
base=json.loads((R/'p14v/protocol.json').read_text())
locked=json.loads((out/'lock.json').read_text())
full=[q for q in locked['table'] if q['model']=='vace' and q['part']=='paired' and q['arm']=='full']
assert len(full)==20 and [t['key'] for t in full[:10]]==[t['key'] for t in full[10:]]
assert {q['seed'] for q in full[:10]}=={11} and {q['seed'] for q in full[10:]}=={23}
jobs=[dict(t,arm=a,group='formats',control=a,prior='') for t in full for a in ['outline','gray']]
items={}
panels=[]
for q in full[:10]:
    k=q['key']
    a=base['assets'][q['photo_path']+'|full']
    src=R/a['file']
    assert sha(src)==a['control_sha256'] and src.is_relative_to(R)
    with np.load(src,allow_pickle=False) as z:
        rgb=np.bitwise_xor.accumulate(z['xor'],axis=0)
        labels=z['labels']
    assert labels.dtype==rgb.dtype==np.uint8 and rgb.shape==(65,480,640,3)
    assert labels.shape==rgb.shape[:3] and set(np.unique(labels))=={0,1,2}
    assert sha256(rgb[0].tobytes()).hexdigest()==a['rgb0']
    assert np.all((labels==1).sum((1,2))>0) and np.all((labels[28:]==2).sum((1,2))>0)
    g=np.empty_like(rgb);l=np.empty_like(rgb)
    g[0]=rgb[0];l[0]=rgb[0]
    g[1:]=np.stack(gray.forward(rgb[1:]))
    traces=[]
    for f in range(1,65):
        o=rgb[f]
        assert np.array_equal(g[f],np.repeat(cv2.cvtColor(o,cv2.COLOR_BGR2GRAY)[:,:,None],3,axis=2))
        shapes=[]
        for lab in (1,2):
            mask=np.uint8(labels[f]==lab)*255
            view,=line.forward(frames=[o],mask=mask,mode='mask')
            assert view.shape==o.shape and view.dtype==np.uint8
            assert np.array_equal(view[:,:,0],view[:,:,2]) and bool((view==0).any())==bool(mask.any())
            shapes.append(view)
        l[f]=np.minimum(*shapes)
        assert l[f].min()==0 and l[f].max()==255 and np.all((l[f]==0)|(l[f]==255))
        traces.append(dict(frame=f,food=int(np.count_nonzero(shapes[0][:,:,0]==0)),tool=int(np.count_nonzero(shapes[1][:,:,0]==0)),
                  outline_delta=float(np.abs(l[f].astype(np.int16)-o).mean()),gray_delta=float(np.abs(g[f].astype(np.int16)-o).mean())))
    assert min(min(x['gray_delta'],x['outline_delta']) for x in traces)>0
    write(out/(k+'.json'),traces)
    for arm,y in [('outline',l),('gray',g)]:
        assert np.array_equal(y[0],rgb[0])
        x=np.empty_like(y);x[0]=y[0];x[1:]=y[1:]^y[:-1]
        assert np.array_equal(y,np.bitwise_xor.accumulate(x,0))
        dest=data/(k+'_'+arm+'.npz')
        with dest.open('xb') as handle:np.savez_compressed(handle,xor=x)
        item=dict(file=dest.relative_to(R).as_posix(),first=a['first'],rgb0=a['rgb0'],parent=sha(src),
             control_sha256=sha(dest),trace=sha(out/(k+'.json')),
             changed=int(np.count_nonzero(np.any(y!=rgb,axis=3))),delta_l1=float(np.abs(y[1:].astype(np.int16)-y[:1]).mean()))
        assert item['changed']>0 and item['delta_l1']>0
        items[q['photo_path']+'|'+arm]=item
        print(k,arm,'frame0 unchanged, changed px',item['changed'],'mean L1 from first',item['delta_l1'],flush=True)
    panels.append(np.hstack([cv2.resize(img,(272,204),interpolation=cv2.INTER_AREA) for img in (rgb[0],l[51],g[51],rgb[51])]))
assert len(items)==20 and len(jobs)==40
Image.fromarray(np.vstack(panels)).save(out/'inputs_f51.png')
write(out/'protocol.json',dict(tag='p14x',model='vace',groups=['formats'],lock=LOCK,extension=sha(R/'PICKUP_VACE_INPUTS_20261214.md'),
         script=sha(Path(__file__)),assets=items,tasks=jobs,code=digests,opencv=cv2.__version__,panel=sha(out/'inputs_f51.png')))
print('ready',len(jobs),sha(out/'protocol.json'),flush=True)
