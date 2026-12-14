from paper_gallery14 import *
from paper_guide14 import copy
import re
def snapshot(tag,pdf):
    dest=P/tag
    assert not dest.exists()
    shutil.copytree(P/'pointLTX2',dest)
    assert len(list((dest/'streams').glob('*.mp4')))==90
    (dest/'photos').mkdir()
    disk=read(P/'disk_audit.json')['cases']
    for k in ACTIONS[:6]:
        a=disk[k];source=ROOT/a['source']
        assert sha(source)==a['sha']
        with np.load(source,allow_pickle=False) as z:
            Image.fromarray(z['xor'][0]).save(dest/'photos'/(a['photo']+'.png'))
    hashes={str((P/group/t['file']).relative_to(ROOT).as_posix()):t['sha'] for group in ['ct14s','ct14l'] for t in read(P/group/'finished.json')}
    records=[r for r in collect(['archive','p14s','ct14s','p14m','p14f','p14a','p14r','ct14l']) if r['task']['model']=='ltx']
    assert len(records)==179
    prompt=[]; clips={}; rows=[]
    for r in records:
        t=r['task'];name=uid(t);entry=flatten(r,disk)
        entry['prompt']=t['prompt']
        rows.append(entry)
        assert name not in clips and sha(ROOT/r['tracker'])==hashes[r['tracker']]
        if t['prompt'] not in prompt:
            prompt.append(t['prompt'])
        path=dest/'streams'/(name+'.mp4')
        if t['arm'] not in ('image','full','flat'):
            copy(ROOT/r['raw'],path)
        assert sha(path)==r['sha']==sha(ROOT/r['raw'])
        i=entry['site']
        if i is None:
            assert t['arm']=='neutral'
            trace=d=m=vis=None
        else:
            d,m,vis=entry['d'],entry['m'],entry['t_visible']
            curve=np.array(r['motion']['curves'])
            assert curve.shape==(65,3)
            move=curve[:,i]-np.delete(curve,i,axis=1).mean(1)
            assert abs(move[55:].mean()-m)<1e-8
            trace=move.round(3).tolist()
        clips[name]=dict(dish=entry['photo'],origin=entry['photo'],slot=i,prompt=prompt.index(t['prompt']),d=d,m=m,vis=vis,trace=trace,tracks=copy_points(r),sha256=r['sha'])
    meta=dict(kind='ltx',actions=ACTIONS,choices=CHOICE,sites=SITES,prompts=prompt,clips=clips,lock=LOCK)
    script='const STUDY='+json.dumps(meta,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')+';\n'
    (dest/'study.js').write_text(script,encoding='utf8')
    data=dest/'statistics'
    data.mkdir()
    stats,acts,photos=tables(rows,['ltx'],{'main','factor','source'})
    single,matrix=select(rows,['ltx'])
    for k,x in [('estimates',stats),('estimates_actions',acts),('estimates_photos',photos),('movies',rows),('choice_matrix',matrix),('single',single)]:
        dumpcsv(data/(k+'.csv'),x)
    for k,p in [('plane_ltx','supplement/lplane/statistics'),('source','supplement/lsource/statistics'),('factors','supplement/lpose2/effects'),('calibration','observer/summary1/pooled'),('mobile','tables/ltx1/primary_clips'),('levels','tables/ltx1/levels'),('projected','tables/ltx1/surface_pairs'),('trajectory','travel/pilot1/summary'),('visibility','article/assets/counts1/visibility')]:
        copy(P/(p+'.csv'),data/(k+'.csv'))
    copy(pdf,dest/'paper.pdf')
    copy(P/'article/assets/ground1/source.html',dest/'source.html')
    copy(P/'switch/pilot/s2.html',dest/'switch.html')
    for f in ['observer','response_ltx','source','contact','motion']:
        copy(P/'article/fig06'/(f+'.pdf'),data/(f+'.pdf'))
    html=TEMPLATE.read_text(encoding='utf8')
    for old,new in [
        ('01 – 06','LTX-2.5'),("'wrist','support','formats']","'wrist','support']"),
        ("plate||mode==='support'?['ltx']:mode==='formats'?['vace']:['ltx','vace']","['ltx']"),
        ('6 张开发照片 · 10 个可行动作 · 2 个模型 · 262 段原片 + 40 段补充','LTX-2.5 · 6 张开发照片 · 10 个可行动作 · 179 段原片'),
        ('6 development photos · 10 feasible actions · 2 models · 262 main + 40 additional clips','LTX-2.5 · 6 development photos · 10 feasible actions · 179 clips'),
        ("'结果导读','跨模型对照'","'动作图表','同盘位置'"),("'Study guide','Across models'","'Per-action plot','Location test'"),
        ("'guide.html#lang='+T('zh','en')","'statistics/response_ltx.pdf'"),
        ("'models.html#lang='","'switch.html#lang='"),
        ('href="statistics/plane_vace.csv">3D / plane (VACE)','href="statistics/observer.pdf">Tracking limits'),
        ('href="statistics/inputs.csv">VACE inputs','href="statistics/trajectory.csv">Path agreement'),
        ('href="statistics/input_clips.csv">VACE input clips','href="source.html">Source crops')]:
        assert old in html,old
        html=html.replace(old,new)
    links=re.findall(r'href="([^"]*)"',html.split('<script src=')[0])
    assert len(links)>=11 and all((dest/s).is_file() for s in links),links
    (dest/'index.html').write_text(html,encoding='utf8')
    cmds=['index.html','geometry.html','source.html','switch.html','paper.pdf']
    assert all((dest/f).is_file() for f in cmds)
    assert len(list((dest/'streams').glob('*.mp4')))==179
    print('LTX',len(clips),'table rows',len(stats),'files',sum(q.is_file() for q in dest.rglob('*')))
if __name__=='__main__':
    assert __debug__ and ROOT==Path.cwd() and len(sys.argv)==3 and sys.argv[1].isalnum()
    snapshot(sys.argv[1],P/'tmp/pdfs'/sys.argv[2]/'main.pdf')
