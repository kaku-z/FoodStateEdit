"""Exploratory old-arm probes only. Never consumes new LTX output."""
from rhythm_decoded_media import manifest,roster,decode,target,pane,DEST,save,sha,Path,sys,np,cv2,utc
from rhythm_decoded_flow import observe,PARAMS
import traceback


def scout(folder):
    logs=[]
    sheets=[[],[]]
    for row in roster():
        src=manifest(row,'old')
        clip=decode(src,'raw')
        mask,radius=target(row)
        obs,arr=observe(clip,mask,radius)
        key=row['key']
        np.savez_compressed(folder/(key+'.npz'),**arr)
        save(folder/(key+'.json'),dict(row=row,source=src,observation=obs))
        logs.append(dict(key=key,record_sha256=sha(folder/(key+'.json'))))
        for k,d in enumerate(obs['windows']):
            fields=[d.get(t) for t in ('initial','at28','at44','appearance','count','hull_ratio','consensus')]
            print(key,k,fields,d.get('rejected'),end=' ',flush=True)
            if 'clocks' in d:
                for b,v in d['clocks'].items():
                    print(b,v.get('onset'),v.get('half'),round(v['displacement_R'][-1],2),
                          round(v['fraction'][1],3) if 'fraction' in v else None,end=' ',flush=True)
            print(flush=True)
            pts=arr['tracks_'+str(k)]
            sel=d['cohort'] if 'cohort' in d else []
            sheets[k].append(pane(clip,mask,radius,key,pts[:,sel]))
    save(folder/'records.json',logs)
    for k,panels in enumerate(sheets):
        assert cv2.imwrite(str(folder/('cohort_'+str(k)+'.jpg')),np.vstack(panels),
                           [cv2.IMWRITE_JPEG_QUALITY,95])


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    out=DEST/('decoded_'+sys.argv[1])
    out.mkdir(parents=True)
    srcs=sorted(Path(__file__).parent.glob('rhythm_decoded*.py'))
    save(out/'start.json',dict(utc=utc(),sources={k.name:sha(k) for k in srcs},rules=PARAMS))
    try:
        scout(out)
    except Exception:
        save(out/'failure.json',dict(utc=utc(),traceback=traceback.format_exc()))
        raise

