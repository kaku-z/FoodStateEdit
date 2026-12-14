"""Predeclared two selectors evaluated with the same SAM image and the same offset clicks."""
from prepare_projected_pickup import np,cv2,read,save,sha,load,Image,Path,sys,OUT,ROOT
from build_transfer_gallery import BASE,NAMES,copy
from decode_click_scene import region
from sam_pair import select
import json

S=Path(__file__).parent
METHODS=('point','agreement')


def iou(a,b):
    assert a.shape==b.shape==(480,640) and a.any() and b.any()
    return float((a&b).sum()/(a|b).sum())


def choose(obs,xy):
    a=np.stack([region(m,xy) for m in obs['instances']])
    size=a.sum((1,2))
    keep=(size>150)&(size<.09*480*640)
    scores=obs['scores']
    assert a.shape==(3,480,640) and scores.shape==(3,) and np.isfinite(scores).all()
    row=dict(areas=size.tolist(),scores=scores.tolist(),admissible=keep.tolist())
    if not keep.any():
        return row|dict(rejected='no point component in admissible size range'),{}
    i=int(np.argmax(np.where(keep,scores,-np.inf)))
    assert a[i,xy[1],xy[0]]
    b,food,trace=select(obs,xy)
    assert np.array_equal(b,a[trace['point']]) and food[xy[1],xy[0]]
    row.update(ids=[i,trace['point']],food=trace['food'],merit=np.max(trace['joint'],1).tolist())
    return row,dict(point=a[i],agreement=b)


def stats(rows):
    pairs=[r for r in rows if 'rejected' not in r]
    assert pairs
    out=dict(requests=len(rows),answered=len(pairs),rejected=len(rows)-len(pairs),
             changed=sum(r['pixels_changed']>0 for r in pairs))
    for m in METHODS:
        out[m]={k:float(np.mean([r[m][k] for r in pairs])) for k in ('iou','missing','outside','self_iou','pixels')}
        out[m]['iou_min']=min(r[m]['iou'] for r in pairs)
    d=np.array([r['agreement']['iou']-r['point']['iou'] for r in pairs])
    out.update(higher=int((d>0).sum()),equal=int((d==0).sum()),lower=int((d<0).sum()))
    assert out['higher']+out['equal']+out['lower']+out['rejected']==len(rows)
    return out


def edge(mask,color,path):
    m=mask.astype('uint8')
    band=cv2.morphologyEx(m,cv2.MORPH_GRADIENT,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    rgba=np.zeros((*m.shape,4),np.uint8)
    rgba[band>0]=[*color,255]
    Image.fromarray(rgba).save(path)


def write_trial(dest):
    protocol=OUT/'sam_repeat_points.json'
    spec=read(protocol)
    R=OUT/'sam_repeat'
    record=read(R/'finished.json')
    assert spec['algorithm']==sha(S/'sam_pair.py') and spec['sam_script']==sha(S/'observe_click_scene.py')
    assert sha(protocol)==record['protocol'] and sha(S/'sam_repeat.py')==record['code']
    source=OUT/'click_observations'
    origin=read(source/'completed.json')
    assert origin['requests']==spec['requests'] and origin['script_sha']==spec['sam_script']
    assert len(record['rows'])==6
    dest.mkdir()
    selected={}
    for c,obsrow,rep in zip(spec['coordinates'],origin['rows'],record['rows'],strict=True):
        name=c['id']
        assert obsrow['file']==name+'.png' and rep['file']==name+'.npz'
        assert rep['central_exact'] and rep['offset_requests']==16
        assert sha(R/rep['file'])==rep['sha'] and sha(source/rep['file'])==obsrow['arrays_sha']
        data=load(R/rep['file'])
        original=load(source/rep['file'])
        assert data['instances'].shape==(17,3,480,640) and data['scores'].shape==(17,3)
        assert data['instances'].dtype==bool and data['scores'].dtype==np.float32
        assert data['clicks'].tolist()==c['xy']
        for f in ('instances','scores'):
            assert np.array_equal(data[f][0],original[f])
        decisions=[]
        for j,xy in enumerate(c['xy']):
            obs=original|dict(instances=data['instances'][j],scores=data['scores'][j])
            a,m=choose(obs,xy)
            decisions.append((dict(id=name,idx=j,xy=xy,ring=[0,.5,.8][(j+7)//8])|a,m))
        assert np.array_equal(decisions[0][1]['point'],np.array(Image.open(BASE/'click/measurements'/name/'target.png'))>0)
        assert np.array_equal(decisions[0][1]['agreement'],np.array(Image.open(BASE/'sam_pair1'/name/'target.png'))>0)
        selected[name]=decisions
    save(dest/'choices.json',[a for run in selected.values() for a,_ in run])
    # Read the frozen old contours only after writing every decision.
    key=read(BASE/'click_key.json')
    results=[]
    for c,req in zip(spec['coordinates'],spec['requests'],strict=True):
        name=c['id']
        folder=dest/name
        folder.mkdir()
        photo=OUT/'click_inputs'/req['file']
        assert name==photo.stem and sha(photo)==req['sha256']
        copy(photo,folder/'image.png')
        path=BASE/key[name]['src']
        assert sha(path)==key[name]['src_sha']
        scene=load(path)
        ref=scene['target'].astype(bool)
        assert np.array_equal(scene['photo'],np.array(Image.open(photo))) and ref.shape==(480,640)
        y,x=np.where(ref)
        box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        edge(ref,[255,208,71],folder/'reference.png')
        answers=selected[name]
        group=[]
        for a,m in answers:
            x,y=a['xy']
            a.update(in_reference=bool(ref[y,x]))
            if m:
                a.update(pixels_changed=int(np.count_nonzero(m['point']^m['agreement'])))
                for tag,b in m.items():
                    a[tag]=dict(pixels=int(b.sum()),iou=iou(b,ref),missing=int((ref&~b).sum()),
                                outside=int((~ref&b).sum()),self_iou=iou(b,answers[0][1][tag]))
                    edge(b,[42,255,221],folder/(str(a['idx'])+'_'+tag+'.png'))
            group.append(a)
        results.append(dict(name=name,cn=NAMES[key[name]['name']],kind=key[name]['name'],radius=c['radius'],box=box,
                       ref_area=int(ref.sum()),points=group,stats=stats(group[1:])))
        z=results[-1]['stats']
        print(name,z['answered'],z['changed'],*(round(z[t][k],5) for k in ('iou','self_iou') for t in METHODS),flush=True)
    offsets=[r for s in results for r in s['points'][1:]]
    assert len(offsets)==96
    equal_photo={tag:{k:float(np.mean([s['stats'][tag][k] for s in results])) for k in ['iou','missing','outside','self_iou']} for tag in METHODS}
    summary=dict(design=spec['design'],limitations=spec['limitations'],captured=sha(R/'finished.json'),
                 protocol_sha=sha(protocol),decisions_sha=sha(dest/'choices.json'),offsets_inside_ref=sum(r['in_reference'] for r in offsets),
                 pooled=stats(offsets),center=stats([s['points'][0] for s in results]),
                 near=stats([r for r in offsets if r['ring']==.5]),far=stats([r for r in offsets if r['ring']==.8]),
                 equal_photo=equal_photo,photos=results)
    print('pooled',summary['pooled'],'equal_photo',equal_photo,'inside',summary['offsets_inside_ref'],flush=True)
    save(dest/'summary.json',summary)
    template=(S/'sam_offsets.html').read_text(encoding='utf8')
    assert template.count('/*DATA*/')==1
    with (dest/'index.html').open('x',encoding='utf8') as f:
        f.write(template.replace('/*DATA*/',json.dumps(summary,ensure_ascii=False,allow_nan=False)))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    write_trial(BASE/sys.argv[1])
