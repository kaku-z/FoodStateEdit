"""Publish raw supplemental runs alongside the corresponding frozen requests."""
from pathlib import Path
import sys
import json
from build_transfer_gallery import BASE,OUT,NAMES,TYPE,copy,inspect_movie,read,save,sha


def archive(tag,name):
    batch=OUT/tag
    settings=read(batch/'settings.json')
    inputs=OUT/settings['input']
    source=read(inputs/'protocol.json')
    jobs=read(batch/'finished.json')
    assert len(source['cases'])==len(jobs)>0 and sha(inputs/'protocol.json')==settings['protocol_sha256']
    assert settings['project_hooks']==[] and settings['seed']==source['seed']==11
    fixed=OUT/'ltx_transfer'
    old=read(fixed/'settings.json')
    for k in ('device','sdk_sha256','torch','sigmas','frame_rate','num_frames','guide_strength',
              'guide_frames','layout_stages','quantization','width','height','extra_event_references'):
        assert settings[k]==old[k],k
    dest=BASE/name
    dest.mkdir()
    rows=[]
    for x,j in zip(source['cases'],jobs,strict=True):
        key=x['key']
        assert key==j['case'] and j['arm']=='planned' and j['reference_videos']==1
        assert j['first_sha256']==x['first_sha256']==sha(inputs/key/'first.png')
        assert j['layout_sha256']==[x['control']['sha256']]==[sha(inputs/key/'planned.mp4')]
        assert x['prior_image_only_protocol']==old['protocol_sha256']
        reference=read(fixed/'image_only'/key/'11'/'complete.json')
        assert j['prompt']==x['prompt']==reference['prompt']
        assert reference['first_sha256']==j['first_sha256'] and reference['seed']==j['seed']==11
        assert sha(BASE/x['from_dir']/'control.npz')==x['condition_sha']
        pairs=[('image_only',fixed/'image_only'/key/'11')]
        orig,=[q for q in read(OUT/old['input']/'protocol.json')['cases'] if q['key']==key]
        assert (fixed/'planned'/key).is_dir()==(orig['exit_code']==0)
        if orig['exit_code']==0:
            pairs.append(('initial',fixed/'planned'/key/'11'))
        pairs.append(('extra',batch/'planned'/key/'11'))
        row=dict(key=key,parent=x['from_dir'],movies={})
        for method,p in pairs:
            raw=p/'raw.mp4'
            r=read(p/'complete.json')
            assert r['raw_sha256']==sha(raw)
            assert r['first_sha256']==reference['first_sha256'] and r['prompt']==reference['prompt']
            assert r['case']==key and r['seed']==11 and (r['width'],r['height'],r['frames'],r['fps'])==(768,576,65,24)
            inspect_movie(raw,768,576)
            path=dest/key/(method+'.mp4')
            copy(raw,path)
            row['movies'][method]=path.relative_to(dest).as_posix()
        copy(inputs/key/'first.png',dest/key/'first.png')
        print(key,list(row['movies']),flush=True)
        rows.append(row)
    save(dest/'clips.json',rows)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    archive(sys.argv[1],sys.argv[2])
