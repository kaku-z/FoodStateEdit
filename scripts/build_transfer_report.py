"""Archive the transfer experiment, keeping the fixed matrix and follow-ups separate."""
from pathlib import Path
from shutil import copytree
from html import escape
import sys
import json
from build_transfer_gallery import BASE,TYPE,NAMES,TOOLS,copy,read,save,sha

TEMPLATE=Path(__file__).parent/'transfer_gallery'/'experiment.html'


def click_table(click):
    metrics=read(click/'overlap.json')['rows']
    report=read(click/'grid'/'attempts.json')
    rows=report['rows']
    assert len(metrics)==6 and len(rows)==18 and sum(x['status']=='control' for x in rows)==report['n']
    clips=read(BASE/'auto_scene'/'clips.json')
    filmed={q['key']:q for q in clips}
    assert report['n']==len(filmed)
    headers='<tr><th>照片</th><th>选区交并比</th><th>建立场景</th>'+''.join('<th>'+TYPE[k]+'</th>' for k in TOOLS)+'</tr>'
    labels={'observation_failed':'上游中止','planning_failed':'规划中止','control':'可规划'}
    body=[]
    for m in metrics:
        val=('%.3f'%m['selected_IoU']) if 'selected_IoU' in m else '无选区'
        line='<td>'+NAMES[m['name']]+'</td><td>'+val+'</td><td>'+('完成' if m['exit_code']==0 else '中止')+'</td>'
        for t in TOOLS:
            q,=[x for x in rows if x['sample']==m['id'] and x['tool']==t]
            state=q['status']
            if state=='control':
                key=m['name']+'_'+t
                assert filmed[key]['parent']==(click.name+'/grid/'+q['id'])
                reference='initial' if 'initial' in filmed[key]['movies'] else 'image_only'
                line+=f'<td><button data-scene="{key}" data-ref="{reference}" data-label="{NAMES[m["name"]]} · {TYPE[t]}">看成片</button></td>'
            else:
                line+='<td class="no">'+labels[state]+'</td>'
        body.append('<tr>'+line+'</tr>')
    return '<table><thead>'+headers+'</thead><tbody>'+''.join(body)+'</tbody></table>'


def build(click,dest,report):
    dest.mkdir()
    notes=read(BASE/report)
    assert set(notes['scoop'])=={'potato_spoon','pineapple_spoon'}
    assert set(notes)=={'matrix','click','scoop'}
    fixed=BASE/'showcase'
    assert read(fixed/'matrix.json')['n']==10
    assert all(sha(fixed/p)==h for p,h in read(fixed/'sha256.json').items())
    copytree(fixed,dest/'matrix')
    copytree(BASE/'supplement',dest/'scoop')
    copytree(BASE/'auto_scene',dest/'auto')
    for file in ('control_grid.png','generated_grid.png','pairs.mp4'):
        copy(BASE/file,dest/file)
    copy(click/'overlap.png',dest/'overlap.png')
    copy(click/'overlap.json',dest/'overlap.json')
    copy(click/'grid'/'attempts.json',dest/'attempts.json')
    copy(BASE/'cross'/'supplementary_support.json',dest/'support.json')
    copy(BASE.parents[1]/'docs'/'PICKUP_TRANSFER_20261213.md',dest/'report.md')
    html=TEMPLATE.read_text(encoding='utf8')
    for key,val in [('@@OBS@@',escape(notes['matrix'])),('@@CLICK@@',escape(notes['click'])),
                    ('@@MATRIX@@',click_table(click)),
                    ('@@NOTES@@',json.dumps(notes['scoop'],ensure_ascii=False).replace('</','<\\/'))]:
        assert html.count(key)==1
        html=html.replace(key,val)
    assert '@@' not in html
    (dest/'index.html').write_text(html,encoding='utf8')
    files={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    save(dest/'hashes.json',files)
    print('archive',len(files),'files')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    build(BASE/sys.argv[1],BASE/sys.argv[2],sys.argv[3])
