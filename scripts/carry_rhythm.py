"""Follow points sampled only in the first picture. Never replace a missing observation."""
from rhythm_decoded import LOCK,codebook,target,observe,assess,summary,pane,utc
from carry_media import HUB,BASE,SELECT,sha,read,save,open_media,sys,np,cv2,Path

DEST=BASE/'carry_rhythm'


def freeze():
    assert read(LOCK)['protocol']==codebook()
    rows=read(BASE/'coupled1/inputs.json')['cases']
    assert len(rows)==10 and {r['key'] for r in rows}==set(SELECT)
    data=[]
    for r in rows:
        root=Path(r['src'])
        y=root/'scene.npz'
        h=sha(y)
        assert h==read(BASE/'coupled1'/r['key']/'complete.json')['request']['scene.npz']
        row=dict(key=r['key'],src=root.relative_to(BASE).as_posix(),scene=h)
        mask,radius=target(row)
        assert mask.any() and radius>0
        data.append(row)
    DEST.mkdir()
    rec=dict(utc=utc(),script=sha(Path(__file__)),observer=sha(LOCK),rows=data,models=['ltx','vace'],
             decode='BGR, LTX native 768x576. For measurement only, VACE 640x480 resized linearly to 768x576.',
             report='carry minus original. Primary clock f28, sensitivity f30. All paired observations and flags. No new thresholds.')
    save(DEST/'protocol.json',rec)
    print('locked',len(data),sha(DEST/'protocol.json'))


def run(model):
    rec=read(DEST/'protocol.json')
    assert rec['observer']==sha(LOCK) and rec['script']==sha(Path(__file__)) and read(LOCK)['protocol']==codebook()
    assert model in rec['models']
    old_hw=(576,768) if model=='ltx' else (480,640)
    folder=DEST/model
    folder.mkdir()
    cases={}
    stills=[[],[]]
    for r in rec['rows']:
        k=r['key']
        assert sha(BASE/r['src']/'scene.npz')==r['scene']
        mask,radius=target(r)
        item,=[e for e in read(HUB/model/'data.json') if e['key']==k]
        arms=[]
        for i,meta in enumerate(item['files']):
            movie=HUB/model/k/f'{i}.mp4'
            assert sha(movie)==meta['raw_sha256']
            cap=open_media(movie)
            assert cap.get(5)==24.
            rgb=np.empty((65,576,768,3),dtype=np.uint8)
            for f in range(65):
                got,bgr=cap.read()
                assert got and bgr.dtype==np.uint8 and bgr.shape==(*old_hw,3)
                rgb[f]=bgr if model=='ltx' else cv2.resize(bgr,(768,576),interpolation=cv2.INTER_LINEAR)
            assert not cap.read()[0]
            cap.release()
            obs,tracks=observe(rgb,mask,radius)
            report=assess(obs)
            a=obs['windows'][0]
            ids=a['cohort'] if 'cohort' in a else []
            stills[i].append(pane(rgb,mask,radius,k,tracks['tracks_0'][:,ids]))
            prefix=folder/(k+'_'+str(i))
            np.savez_compressed(prefix.with_suffix('.npz'),**tracks)
            save(prefix.with_suffix('.json'),dict(key=k,arm=i,sha=meta['raw_sha256'],observation=obs,
                        measurement=report,track_hash=sha(prefix.with_suffix('.npz'))))
            arms.append(report)
        print(k,[v['status'] for v in arms],flush=True)
        cases[k]=arms
    for i in range(2):
        assert cv2.imwrite(str(folder/f'points_{i}.jpg'),np.vstack(stills[i]),[cv2.IMWRITE_JPEG_QUALITY,96])
    pairs=[(k,y,x) for k,(x,y) in cases.items() if x['status']==y['status']=='observed']
    stable=[(k,y,x) for k,y,x in pairs if not x['flags'] and not y['flags']]
    result=summary(pairs)
    save(folder/'summary.json',dict(utc=utc(),model=model,protocol=sha(DEST/'protocol.json'),
            cases=cases,paired=result,unflagged=summary(stable)))
    print(model,len(pairs),len(stable),result['28'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    if sys.argv[1]=='freeze':
        freeze()
    else:
        run(sys.argv[1])
