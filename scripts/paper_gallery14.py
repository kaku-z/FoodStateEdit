"""Build self-contained plate comparison or the full offline paper supplement. No video re-encoding."""
from paper_effects14 import *
from PIL import Image
import shutil,base64,io,json

TEMPLATE=ROOT/'scripts/paper_gallery14.html'
def article_files(dest,pdf):
    data=dest/'statistics'
    data.mkdir()
    ref=read(P/'statistics/summary.json')
    assert ref['locks']==LOCK and ref['n']==262
    for name,digest in ref['files'].items():
        p=P/'statistics'/name
        assert sha(p)==digest
        shutil.copyfile(p,data/name)
    for output,src in [('mobile','order/joined/effects'),('plane_ltx','supplement/lplane/statistics'),
                       ('plane_vace','supplement/vplane/statistics'),('source','supplement/lsource/statistics'),
                       ('factors','supplement/lpose2/effects'),('calibration','observer/summary1/pooled'),
                       ('inputs','formats/effects'),('input_clips','formats/all')]:
        shutil.copyfile(P/(src+'.csv'),data/(output+'.csv'))
    assert pdf.is_file() and pdf.suffix=='.pdf'
    shutil.copyfile(pdf,dest/'paper.pdf')

def copy_points(q):
    with np.load(ROOT/q['tracker'],allow_pickle=False) as z:
        pts=z['tracks'][:,:27]
        visible=z['visible'][:,:27]
        assert pts.shape==(65,27,2) and visible.shape==(65,27) and visible.dtype==bool
        assert np.isfinite(pts[visible]).all()
        assert np.array_equal(visible.reshape(65,3,9).mean(-1),q['motion']['visibility_by_frame'])
    return [[p if v else None for p,v in zip(frame,ok,strict=True)]
            for frame,ok in zip(np.round(pts.astype(float),2).tolist(),visible,strict=True)]

def bundle(kind,out,pdf):
    assert __debug__ and kind in ('plate','complete')
    small=kind=='plate'
    records=collect(['archive','p14s','ct14s'] if small else TAGS)
    if small:
        records=[r for r in records if r['task']['part']=='choice']
        assert len(records)==30 and all(r['task']['model']=='ltx' for r in records)
    else:
        assert len(records)==262 and {uid(r['task']) for r in records}=={uid(t) for t in spec()['table']}
    assert not out.exists()
    dest=out.parent if small else out
    if not small:
        from paper_formats_analysis14 import supplemental
        records.extend(supplemental())
        assert len(records)==302
        dest.mkdir()
        (dest/'streams').mkdir()
        (dest/'photos').mkdir()
        article_files(dest,pdf)
    disk=read(P/'disk_audit.json')['cases']
    names=[CHOICE[0]] if small else ACTIONS[:6]
    media={}
    for k in names:
        tag=disk[k]['photo']
        p=ROOT/disk[k]['source']
        assert sha(p)==disk[k]['sha']
        with np.load(p,allow_pickle=False) as z:
            photo=z['xor'][0]
            assert photo.shape==(480,640,3) and photo.dtype==np.uint8
        path='photos/'+tag+'.png'
        fh=io.BytesIO()
        Image.fromarray(photo).save(fh,format='PNG')
        if small:
            media[path]=base64.b64encode(fh.getvalue()).decode('ascii')
        else:
            (dest/path).write_bytes(fh.getvalue())
    prompts=[];clips={}
    hashes={u['file']:u['sha'] for tag in (['ct14s'] if small else ['ct14s','ct14l','ct14v','ct14x'])
            for u in [dict(file=(P/tag/v['file']).relative_to(ROOT).as_posix(),sha=v['sha'])
            for v in read(P/tag/'finished.json')]}
    for r in records:
        t=r['task']
        a=flatten(r,disk)
        name=uid(t)
        assert name not in clips
        if t['prompt'] not in prompts:
            prompts.append(t['prompt'])
        source=ROOT/r['raw']
        assert sha(source)==r['sha'] and sha(ROOT/r['tracker'])==hashes[r['tracker']]
        path='streams/'+name+'.mp4'
        if small:
            media[path]=base64.b64encode(source.read_bytes()).decode('ascii')
        else:
            shutil.copyfile(source,dest/path)
            assert sha(dest/path)==r['sha']
        i=a['site']
        if i is None:
            assert t['arm']=='neutral'
            trace=d=m=vis=None
        else:
            m=a['m'];d=a['d'];vis=a['t_visible']
            curve=np.array(r['motion']['curves'])
            assert curve.shape==(65,3)
            motion=curve[:,i]-np.delete(curve,i,axis=1).mean(1)
            assert abs(motion[55:].mean()-m)<1e-8
            trace=np.round(motion,3).tolist()
        clips[name]=dict(dish=a['photo'],origin=a['photo'],slot=i,prompt=prompts.index(t['prompt']),
                         d=d,m=m,vis=vis,trace=trace,tracks=copy_points(r),sha256=r['sha'])
    meta=dict(kind=kind,actions=ACTIONS,choices=CHOICE,sites=SITES,prompts=prompts,clips=clips,lock=LOCK)
    script='const STUDY='+json.dumps(meta,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')+';\n'
    html=TEMPLATE.read_text('utf8')
    if small:
        assert len(media)==31
        script+='STUDY.media={};\n'
        for path,code in media.items():
            mime='image/png' if path.endswith('.png') else 'video/mp4'
            script+="STUDY.media['"+path+"']=URL.createObjectURL(new Blob([Uint8Array.from(atob('"+code+"'),c=>c.charCodeAt(0))],{type:'"+mime+"'}));\n"
        html=html.replace('<script src="study.js"></script>','<script>'+script+'</script>')
        html=html.replace('6 张开发照片 · 10 个可行动作 · 2 个模型 · 262 段原片 + 40 段补充</div>', '西兰花同盘定位</div>')
        with out.open('x',encoding='utf8',newline='\n') as f:
            f.write(html)
        print(out.name,out.stat().st_size,sha(out),flush=True)
    else:
        (dest/'study.js').write_text(script,'utf-8')
        (dest/'index.html').write_text(html,'utf-8')
        import re
        links=[p for p in re.findall(r'href="([^"]*)"',html.split('<script src=')[0])]
        assert len(links)>=11 and all((dest/x).is_file() for x in links)
        print(dest.name,len(clips),'videos',len(links),'linked documents',flush=True)

if __name__=='__main__':
    kind,tag=sys.argv[1:3]
    assert tag.isalnum()
    if kind=='plate':
        assert len(sys.argv)==3
        bundle(kind,P/(tag+'.html'),None)
    else:
        assert kind=='complete' and len(sys.argv)==4
        bundle(kind,P/tag,P/sys.argv[3])
