"""Build the offline reading guide only after all matched outputs have been received."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit
from hashlib import sha256
import json,csv,sys,shutil,subprocess

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/pickup_paper_20261214'
MODELS={'ltx':'LTX-2.5','vace':'Wan2.1-VACE','wan22':'Wan2.2-VACE-Fun','h3ref':'MiniMax-H3'}
LABELS={'image':('照片与文字','Photo + text'),'flat':('平面','Plane'),'full':('立体','Solid'),
        'photo':('照片与文字','Photo + text'),'planned':('加入规划','With plan')}
TABLES=['primary_clips','matched_effects','surface_pairs','surface_effects','levels','multi','multi_changes','multi_pairs','switch','pairs']

class Targets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=set()
    def handle_starttag(self,name,attrs):
        if name in ('img','a'):
            self.links.add(urlsplit(dict(attrs)['src' if name=='img' else 'href']).path)

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def copy(f,dest):
    assert f.is_file() and not dest.exists(),dest
    shutil.copyfile(f,dest)
    assert sha(dest)==sha(f)

def rows(f):
    with f.open(encoding='utf-8-sig') as s:
        return list(csv.DictReader(s))

def display(records,transfer):
    result=[]
    prev=None
    for r in records:
        tag=r['role'] if transfer else r['arm']
        model=r['model']
        if tag=='native':
            role={'ltx':'LTX · No LoRA','h3ref':'FL2VA'}[model]
        else:
            zh,en=LABELS[tag]
            role=f'<span class="z">{zh}</span><span class="e">{en}</span>'
        n=int(r['n'])
        score=[int(r[q+'_first_count']) for q in ('d','m')]
        assert min(score)>=0 and max(score)<=n
        change=model!=prev
        style=('group ' if change else '')+('solid' if tag in ['full','planned'] else 'ref' if tag=='native' else '')
        values=[MODELS[model] if change else '',role]+[str(x)+'/'+str(n) for x in score]
        if transfer:
            assert n==10
            values.extend([f"{float(r['S']):.3f}",f"{float(r['f0_local_l1']):.1f}"])
        else:
            assert n=={'ltx':30,'vace':20}[model]
            values.extend([f"{float(r['d']):+.1f}",f"{float(r['m']):+.1f}",f"{float(r['t_visible']):.1%}"])
        result.append(f'<tr class="{style.strip()}">'+''.join('<td>'+s+'</td>' for s in values)+'</tr>')
        prev=model
    return '\n'.join(result)

def generate(dest,figures,stats):
    assert len(list((dest/'streams').glob('*.mp4')))==406
    assert len(list((dest/'reproduce/tracks').glob('*.npz')))==406
    folder=dest/'guide'
    folder.mkdir()
    copy(P/'article/assets/ground1/source.html',dest/'source.html')
    copy(P/'article/assets/counts1/visibility.csv',folder/'visibility.csv')
    copy(figures/'residue.png',folder/'residue.png')
    for name in ['selection','observer','response_ltx','response_vace','contact','transfer']:
        copy(figures/(name+'.pdf'),folder/(name+'.pdf'))
        if name in ('selection','observer'):
            subprocess.run(['pdftoppm','-png','-singlefile','-scale-to','1560',str(folder/(name+'.pdf')),str(folder/name)],check=True)
    receipt=json.loads((stats/'receipt.json').read_bytes())
    assert receipt['mode']=='all'
    for name in TABLES:
        filename=name+'.csv'
        assert receipt['hashes'][filename]==sha(stats/filename)
        copy(stats/filename,folder/filename)
    level=rows(folder/'levels.csv')
    multi=rows(folder/'multi.csv')
    assert len(level)==6 and len(multi)==10
    a=[r for r in level if r['model']=='ltx']
    assert [(r['arm'],int(r['m_first_count'])) for r in a]==[('image',10),('flat',30),('full',30)]
    copy(Path(__file__).with_name('paper_matrix14.html'),dest/'compare.html')
    template=Path(__file__).with_name('paper_guide14.html').read_text('utf-8')
    assert template.count('__MAIN__')==template.count('__CROSS__')==1
    page=template.replace('__MAIN__',display(level,False)).replace('__CROSS__',display(multi,True))
    nav=Targets()
    nav.feed(page)
    assert len(nav.links)>=19
    assert all((dest/name).is_file() for name in nav.links),sorted(x for x in nav.links if not (dest/x).is_file())
    with (dest/'guide.html').open('x',encoding='utf-8') as f:
        f.write(page)
    print('guide',len(nav.links),'local paths',len(level),'primary',len(multi),'backend rows')

if __name__=='__main__':
    _,target,figs,tag=sys.argv
    assert __debug__ and ROOT==Path.cwd() and all(q.isalnum() for q in [target,figs,tag])
    generate(P/target,P/'article'/figs,P/'tables'/tag)
