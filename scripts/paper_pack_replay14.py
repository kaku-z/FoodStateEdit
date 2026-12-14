"""Archive the unrounded tracks and plain CSV data needed for the primary reproducibility check."""
from pathlib import Path
from collections import Counter
import sys,json,shutil
import paper_replay14 as replay

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/pickup_paper_20261214'
GROUPS={'ct14s':60,'ct14l':129,'ct14v':73,'ct14x':40,'ct14n':39,'ct14z':26,'ct14h':39}
ID=['id','model','part','arm','key','photo','seed','site']
METRICS=['d','m','d_first','m_first','t_visible']+[a+'_site'+str(i) for a in ['d','m'] for i in range(3)]


def inputs():
    src=replay.read(P/'statistics/movies.csv')
    src.extend(r for r in replay.read(P/'formats/all.csv') if r['arm'] in ('outline','gray'))
    src.extend(r for r in replay.read(P/'cross/stock1/all.csv') if r['model']=='ltxstock')
    src.extend(r for r in replay.read(P/'cross/all1/clips.csv') if r['model'] in ('wan22','h3ref','h3fl'))
    assert len(src)==len({r['id'] for r in src})==len({r['tracks'] for r in src})==406
    assert Counter(r['model'] for r in src)=={'ltx':179,'vace':123,'ltxstock':39,'wan22':26,'h3ref':26,'h3fl':13}
    return src


def pack(dest):
    src=inputs()
    assert len(list((dest/'streams').glob('*.mp4')))==406
    lookup={}
    for group,count in GROUPS.items():
        rows=json.loads((P/group/'finished.json').read_text())
        assert len(rows)==count
        for t in rows:
            lookup[(P/group/t['file']).relative_to(ROOT).as_posix()]=t
    assert len(lookup)==406
    root=dest/'reproduce'
    root.mkdir()
    (root/'tracks').mkdir()
    shutil.copyfile(ROOT/'scripts/paper_replay14.py',root/'read_sites.py')
    shutil.copyfile(ROOT/'docs/PICKUP_RECOMPUTE_20261214.md',root/'README.md')
    (root/'requirements.txt').write_text('numpy==2.2.5\nopencv-python==4.13.0.92\n',encoding='ascii')
    manifests=[];reference=[]
    for r in src:
        name=r['id']
        file=ROOT/r['tracks']
        t=lookup.pop(r['tracks'])
        q=t['task']
        assert t['sha']==replay.digest(file) and t['raw_sha256']==r['sha256']
        assert (q['arm'],q['key'],str(q['seed']))==(r['arm'],r['key'],r['seed'])
        assert q['model']==('ltx' if r['model']=='ltxstock' else r['model'])
        assert r['sha256']==replay.digest(dest/'streams'/(name+'.mp4'))
        p=root/'tracks'/(name+'.npz')
        shutil.copyfile(file,p)
        assert t['sha']==replay.digest(p)
        labels={k:r[k] for k in ID}
        manifests.append(dict(**labels,sha256=r['sha256'],track_sha256=t['sha'],prompt=q['prompt']))
        reference.append({**labels,**{k:r[k] for k in METRICS}})
    assert not lookup
    replay.write(root/'manifest.csv',manifests)
    replay.write(root/'expected_clips.csv',reference)
    shutil.copyfile(P/'tables/all1/levels.csv',root/'expected_levels.csv')
    effects=replay.read(P/'tables/all1/matched_effects.csv')
    replay.write(root/'expected_effects.csv',[r for r in effects if r['metric'] in ('d','m')])
    print('Read-only inputs packaged',len(src),len(list((root/'tracks').glob('*.npz'))))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isalnum() and __debug__ and ROOT==Path.cwd()
    pack(P/sys.argv[1])
