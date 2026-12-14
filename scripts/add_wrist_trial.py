"""Export the chopsticks-only branch separately, retaining the complete original matrix unchanged."""
from pathlib import Path
from build_pickup_gallery import exact,OUT,read,KEYS,sha
from prepare_projected_pickup import save
from pickup_pair_movie import pair_movie
import sys


def attach(name):
    g=OUT/name
    # Work on the new one only, retaining the earlier site.
    out=g/'wrist'
    out.mkdir()
    arm='roll24'
    k=KEYS[1]
    exact(OUT/'wrist_control.mp4',out/'control.mp4')
    pair_movie(out/'vace.mp4','panel24',arm,[11,23],[1])
    pair_movie(out/'vace_surface.mp4','panel_surface24','roll_surface24',[11,23],[1])
    pair_movie(out/'ltx.mp4','panel24',arm,[11],[1],'ltx_panel,ltx_roll')
    rawlinks=[]
    entries=[]
    for model,a in [('a100',arm),('a100','roll_surface24'),('ltx_roll',arm)]:
        for s in ([11] if model=='ltx_roll' else [11,23]):
            src=OUT/model/a
            if model=='a100':
                src=src/('with_'+a)
            src=src/k/str(s)
            result=read(src/'complete.json')
            assert sha(src/'raw.mp4')==result['raw_sha256']
            filename=f'{model}_{a}_{s}.mp4'
            exact(src/'raw.mp4',out/filename)
            labels={'ltx_roll':'LTX','a100':'VACE'}
            subtitle=' + 表面约束' if a=='roll_surface24' else ''
            rawlinks.append(f'<a href="wrist/{filename}" target="_blank">{labels[model]}{subtitle} · {s}</a>')
            entries.append(result)
    save(out/'records.json',entries)
    addition="""<details style="padding:14px 0">
    <summary>补充对照 · 筷子转腕后，能看清两侧接触吗？</summary>
    <p>只在西兰花上测试。左侧原计划，右侧在抬起时另加约 36° 转腕。进入和合拢不变。比较时尤其看 f38 附近与末段，两筷是否始终都像碰到了食物。</p>
    <p>并排播放　<a target="_blank" href="wrist/control.mp4">运动控制</a>　<a target="_blank" href="wrist/vace.mp4">VACE</a>　<a target="_blank" href="wrist/vace_surface.mp4">VACE + 表面约束</a>　<a target="_blank" href="wrist/ltx.mp4">LTX-2.5</a></p>
    <p>额外转腕组原片　"""+"　".join(rawlinks)+"""</p></details>"""
    page=g/'index.html'
    text=page.read_text(encoding='utf8')
    assert text.count('<footer>')==1
    archive=read(g/'sha256.json')
    assert all(sha(g/key)==value for key,value in archive.items())
    page.write_text(text.replace('<footer>','<footer>'+addition),encoding='utf8')
    import json
    files={f.relative_to(g).as_posix():sha(f) for f in sorted(g.rglob('*')) if f.is_file() and f.name!='sha256.json'}
    (g/'sha256.json').write_text(json.dumps(files,indent=2),encoding='utf8')
    print(len(files),'verified files')


if __name__=='__main__':
    assert __debug__ and sys.argv[1]=='showcase'
    attach(sys.argv[1])
