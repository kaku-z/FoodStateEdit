from paper_ranges14 import rowset,texrows
from paper_effects14 import *
import shutil,sys
article=P/'article'
base=article/'fig06'
tag=sys.argv[1]
assert __debug__ and tag.isalnum()
stage=P/'tmp/pdfs'/tag
stage.mkdir(parents=True)
def src(n):return (article/(n+'.tex')).read_text(encoding='utf8')
def output(n,txt):
    with (stage/(n+'.tex')).open('x',encoding='utf8') as f: f.write(txt.strip()+'\n')
def subst(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
for name in ['selection','sites','mechanism','motion','thickness','source','spoon','contact','obser'+'ver']:
    assert (base/(name+'.pdf')).is_file()
shutil.copytree(base,stage/'figures')
shutil.copyfile(article/'references.bib',stage/'references.bib')
for name in ['components','method','onset','observer','parallax','readouts','locations','solids']:output(name,src(name))
output('main',subst(src('main'),r'Research draft',r'LTX-2.5 study'))
blocks=src('blocks')
p=blocks.index(r'\begin{table}[t]',blocks.index(r'\label{tab:pose}'))
output('blocks',blocks[:p]+'}\n'+blocks[blocks.index(r'\newcommand{\observerwindow}'):])
design=src('design').splitlines()
lines=[]
for idx,s in enumerate(design):
    if idx==12:
        assert s.startswith(r'\textbf{Generator settings.') and 'Wan2.1' in s
        s=subst(s.split(' Wan2.1')[0],'The main ablations use two fixed pipelines.','All comparisons use one fixed pipeline.')+' The model produces 65 frames at 24 fps, indexed from 0. We use no custom sampling hooks, output compositing or task-specific training.'
    if idx in (14,16,32):
        assert s.startswith(('As an additional baseline',r'\textbf{Transfer.}', 'On Wan2.1'))
        continue
    if idx==18:
        s=subst(s,'13 videos per seed, three seeds for LTX and one for VACE','13 videos per seed for three seeds')
    if idx==28:
        s=subst(s,'VACE uses seeds 11 and 23. ','')
        s=subst(s,'150 videos','90 videos')
    if idx==30:
        s=subst(s,' VACE compares only $00$ with $11$.','')
        s+=' The main experiment, the separate plate, three extra turn and timing configurations and two extra support conditions give $90+39+30+20=179$ distinct outputs.'
    s=s.replace('for LTX and H3','for LTX')
    lines.append(s)
output('design','\n'.join(lines))
output('results',r"""
\input{locations}
For the ten matched actions at seed 11, $S_{\rm path}$ increases from $0.171$ with Photo to $0.985$ with Solid. Measuring the planned input itself gives $0.991$. This check compares against the specified material motion, which was only provided to the planned arm.
\input{solids}
\input{components}
""")
for k in ['abstract','discussion']:output(k,src('ltx_'+k))
f=stage/'figures/deltas.tex'
s=f.read_text(encoding='utf-8')
f.write_text(subst(s,'& -0.0 &','& -0.03 &'),encoding='utf-8')
rows=[flatten(a,read(P/'disk_audit.json')['cases']) for a in collect(['archive','p14s','ct14s','p14m','p14f','p14a','p14r','ct14l']) if a['task']['model']=='ltx']
assert len(rows)==179
stat,acts,pho=tables(rows,['ltx'],{'main','factor','source'})
timing={v['contrast']:v for v in stat if v['part']=='factor' and v['metric']=='onset'}
angle=rowset(P/'supplement/lpose2/effects.csv',['test','measure'],{'period':'mean'})
outputrows=[]
for k,label in [('a0t0','Base'),('a1t0','Angle'),('a0t1','Clock'),('full','Both'),('angle','Angle effect'),('clock','Clock effect'),('interaction','Interaction')]:
    if k=='angle':outputrows.append('rule')
    t=timing[k]
    assert int(t['n'])==10
    outputrows.append([label,*[f"{float(angle[v,k]['photo_mean']):.4f}" for v in ['J','C','common4_J']],f"{float(t['photo_mean']):.2f}",'10/10'])
texrows(stage/'figures/pose_rows.tex',outputrows)
print(stage.name,len(rows),len(outputrows))
