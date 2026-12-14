"""Present the three raw clips and the planned common-site comparison."""
from same_plate_readout import E,LABELS,sys,PLAN,read,Path
from html import escape
assert __debug__ and len(sys.argv)==2
obs=sys.argv[1].strip()
assert len(obs)>15
data=read(E/'result.json')
rows=[]
for i,(key,r) in enumerate(zip(PLAN,data['rows'],strict=True)):
    assert key==r['key']
    s='<tr><th>'+LABELS[i]+'</th>'
    for j,v in enumerate(r['sites']):
        s+=('<td class="hit">' if i==j else '<td>')+f"{v['late']:.3f}</td>"
    rows.append(s+'</tr>')
template=Path(__file__).with_name('same_plate.html').read_text('utf8')
html=template.replace('{{ROWS}}',''.join(rows)).replace('{{OBS}}',escape(obs))
assert not '{{' in html
with (E/'index.html').open('x',encoding='utf8') as f:f.write(html)
print(E/'index.html')
