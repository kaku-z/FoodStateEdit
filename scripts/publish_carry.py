"""Build a synchronized offline player from local raw pairs and controls."""
from pathlib import Path
import sys,csv,json
from carry_media import SELECT,LABELS,BASE,HUB,TYPE,NAMES,read,sha

S=Path(__file__).parent
MODEL={
 'control':'640 × 480 的控制预览，经轻压缩，用来检查位置和动作。下方读数在未经压缩的控制图上计算。',
 'ltx':'LTX-2.5 · 768 × 576，Layout IC-LoRA。片长 65 帧，24 fps，种子 11。未使用项目采样钩子。',
 'vace':'Wan2.1 VACE 1.3B · 640 × 480。片长 65 帧，24 fps，种子 11。仅在同一个模型内比较两段。'}
OUTPUTS={'control':['control'],'ltx':['ltx','control'],'index':['ltx','vace','control']}


def timing(obs):
    if obs['status']=='unresolved':
        assert obs['reasons']
        return '不可测'
    assert obs['status']=='observed'
    f=obs['clocks']['28']['onset'][1]
    return f'第 {f} 帧'+('（有不确定标记）' if obs['flags'] else '')


def publish(stage):
    modes=OUTPUTS[stage]
    metrics=stage+'_measurements.csv'
    assert not (HUB/metrics).exists() and not (HUB/(stage+'.html')).exists()
    bundle=dict(order=modes,models={v:dict(name=LABELS[v],format=MODEL[v]) for v in modes},cases=[])
    controls=read(HUB/'control/data.json')
    assert [v['key'] for v in controls]==SELECT
    shared={}
    checks=[]
    for name in modes:
        meta=read(HUB/name/'data.json')
        assert (HUB/(name+'.mp4')).stat().st_size>0
        notes=read(HUB/name/'notes.json')
        manual=read(BASE/'carry_contrast'/(name+'.json'))
        assert set(notes)==set(SELECT)==set(manual['cases'])
        clock=read(BASE/'carry_rhythm'/name/'summary.json')['cases'] if name!='control' else {}
        assert [v['key'] for v in meta]==SELECT
        shared[name]=(meta,manual,notes,clock)
    for i,r in enumerate(controls):
        k=r['key']
        fd,ac=k.split('_')
        assert len(r['box'])==65 and r['exposed'][-1]==r['mass']
        force='计划中的接触\n叉入后固定连接' if ac=='fork' else f"计划中的峰值法向力\n{r['force']:.2f} 倍自重"
        row=dict(key=k,title=NAMES[fd]+' · '+TYPE[ac],box=r['box'],force=force,modes={})
        for name,(meta,manual,notes,clock) in shared.items():
            folder=HUB/name/k
            files=[sha(folder/(str(j)+'.mp4')) for j in range(2)]
            assert (folder/'strip.jpg').stat().st_size>0 and files[0]!=files[1]
            assert files==(r['display_sha'] if name=='control' else [a['raw_sha256'] for a in meta[i]['files']])
            a=manual['cases'][k]['mean']
            q0,q1=a['baseline']['J'],a['carry']['J']
            text=f"在 f30–64，按原图目标内固定点对计算的明暗保序分为 {q0:.3f} → {q1:.3f}。它会受可见面积和位置偏差影响，不能代表认出同一块的概率。"
            start=['','']
            if name!='control':
                start=[timing(s) for s in clock[k]]
                text+=' 从 f28 算起，持续两帧越过目标等效半径 10% 的时刻为 '+' → '.join(start)+'。'
            row['modes'][name]=dict(note=notes[k],readout=text)
            checks.append([name,k,row['title'],r['mass'],r['rotation'],r['rate'],r['force'],q0,q1,a['delta_J'],a['common_delta'],a['net_single'],*start,*files])
        bundle['cases'].append(row)
    with (HUB/metrics).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('model key action initial_area_px rotation_fraction clock_fraction plan_force_over_weight J_old J_new delta_J common_delta net_single onset_f28_old onset_f28_new sha256_old sha256_new'.split())
        writer.writerows(checks)
    h=(S/'carry_screen.html').read_text('utf-8')
    css=(S/'carry_screen.css').read_text('utf-8')
    js=(S/'carry_screen.js').read_text('utf-8')
    assert h.count('/*STUDY*/')==h.count('src="screen.js"')==h.count('href="screen.css"')==1
    h=h.replace('<link rel="stylesheet" href="screen.css">','<style>'+css+'</style>')
    h=h.replace('<script src="screen.js"></script>','<script>'+js+'</script>')
    h=h.replace('/*STUDY*/',json.dumps(bundle,ensure_ascii=False,allow_nan=False)).replace('href="measurements.csv"','href="'+metrics+'"')
    with (HUB/(stage+'.html')).open('x',encoding='utf-8') as f:
        f.write(h)
    print(stage,modes,len(checks),sha(HUB/(stage+'.html')))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    publish(sys.argv[1])
