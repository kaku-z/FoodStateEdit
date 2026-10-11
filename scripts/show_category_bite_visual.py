"""Full-frame and close-up evidence for the shared two-scale category pipeline."""
import argparse
import html
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--fresh',type=Path)
    a=p.parse_args();root=a.root.resolve();assets=root/'visual_assets';assets.mkdir(exist_ok=True)
    assessment=json.loads((root/'visual_acceptance.json').read_text(encoding='utf-8')) if (root/'visual_acceptance.json').exists() else {}
    findings={r['case']:r for r in assessment.get('cases',[])}
    cards=[];records=[];tiles=[];closeups=[]
    def relative(f):return os.path.relpath(f,root).replace('\\','/')
    def crop_box(mask,size):
        yy,xx=np.where(mask);pad=int(.65*max(np.ptp(xx),np.ptp(yy)))+12;w,h=size
        return max(0,xx.min()-pad),max(0,yy.min()-pad),min(w,xx.max()+pad),min(h,yy.max()+pad)
    for cohort,run in [('调试集',root),*([('新图测试',a.fresh.resolve())] if a.fresh else [])]:
        policy=json.loads((run/'policy.json').read_text());manifest=json.loads((run/'manifest.json').read_text())
        for row in manifest['cases']:
            case=row['id'];folder=run/'cases'/case;context=run/'context'/case
            row_cohort={'initial_16':'原16张（调试）','extension_5':'扩展5张（已查看）'}.get(row.get('cohort'),cohort)
            source=run/row['input'];photo=Image.open(source).convert('RGB')
            selection=json.loads((context/'selection.json').read_text()) if (context/'selection.json').exists() else dict(status='pending')
            frames=[('真实原图',source)];record=dict(case=case,cohort=row_cohort,selection=selection['status'])
            base=folder/'final/qwen_category_sigma0.9_seed11/final.png'
            previous=run/'previous'/case/'seed11.png'
            if previous.exists():base=previous
            if base.exists():frames.append(('修改前' if previous.exists() else '全图阶段',base))
            finals=[]
            for seed in policy['detail_seeds']:
                detail=policy['detail'];f=run/policy.get('final_tree','material_final' if policy.get('material_finish') else 'detail_final')/case/detail['variant']/f'sigma{detail["sigma"]:g}_seed{seed}'/'final.png'
                if f.exists():frames.append((f'修改后 · seed {seed}',f));finals.append(f)
            record['final_count']=len(finals);record['status']='完整输出' if len(finals)==2 else ('自动选口未通过' if selection['status']=='outside_scope' else '运行中')
            if run==root and case in findings:record['visual_finding']=findings[case]
            elements=[]
            for i,(label,file) in enumerate(frames):
                zoom=file;gap=file
                if (context/'selected.png').exists():
                    gap_mask=np.asarray(Image.open(context/'selected.png'))>127
                    gap=assets/(case+'_'+str(i)+'_gap.jpg')
                    Image.open(file).crop(crop_box(gap_mask,photo.size)).save(gap,quality=95)
                mask_file=context/'selected.png' if i==0 else folder/'food_mask.png'
                if mask_file.exists():
                    mask=np.asarray(Image.open(mask_file))>127;im=Image.open(file).convert('RGB')
                    zoom=assets/(case+'_'+str(i)+'.jpg');im.crop(crop_box(mask,im.size)).save(zoom,quality=95)
                elements.append('<figure data-stage="'+('final' if file in finals else 'context')+'"><a href="'+html.escape(relative(file))+'" target="_blank"><img loading="lazy" src="'+html.escape(relative(file))+'" data-full="'+html.escape(relative(file))+'" data-crop="'+html.escape(relative(zoom))+'" data-gap="'+html.escape(relative(gap))+'"></a><figcaption>'+label+'</figcaption></figure>')
            if (folder/'geometry.json').exists():
                geo=json.loads((folder/'geometry.json').read_text());record['head_margin_pixels']=geo['placement']['search']['head_frame_margin_pixels']
                record['heading']=geo['handle_heading_degrees'];record['contact']=geo['spoon']['contact_diagnostics']
            reason=selection.get('reason','')
            if selection['status']=='selected':
                action='整件移走' if selection.get('action','whole_instance')=='whole_instance' else '边缘切取'
                shape=selection.get('chosen',{}).get('cut_geometry','')
                shape={'compact_sector':'紧凑四分之一块','spoon_round_boundary':'勺形边缘一口'}.get(shape,shape)
                reason=action+(' · '+shape if shape else '')
                if selection.get('weak_observation'):reason+=' · 类别识别置信度较低'
            finding=record.get('visual_finding',{})
            visual_label=' · '+finding['label_zh'] if finding else ''
            cards.append('<section><h2>'+case+' · '+row_cohort+' · '+record['status']+html.escape(visual_label)+'</h2><div class="grid">'+''.join(elements)+'</div><p>'+html.escape(reason)+'</p></section>')
            if finals:
                tile=Image.new('RGB',(640,265),'white');draw=ImageDraw.Draw(tile)
                for i,im in enumerate([photo,Image.open(finals[0]).convert('RGB')]):
                    im=im.copy();im.thumbnail((320,240));tile.paste(im,(i*320,25))
                draw.text((5,5),case+' | source / detail seed11',fill='black');tiles.append(tile)
                zooms=[]
                for f in finals:
                    mask=np.asarray(Image.open(folder/'food_mask.png'))>127;im=Image.open(f).convert('RGB');im=im.crop(crop_box(mask,im.size));im.thumbnail((285,240));zooms.append(im)
                close=Image.new('RGB',(600,270),'white');dr=ImageDraw.Draw(close)
                for i,im in enumerate(zooms):close.paste(im,(i*300,25));dr.text((i*300+3,4),case+' / '+str(policy['detail_seeds'][i]),fill='black')
                closeups.append(close)
            records.append(record)
    for name,collection,width,height in [('comparison',tiles,640,265),('both_seeds',closeups,600,270)]:
        if collection:
            sheet=Image.new('RGB',(width*2,height*((len(collection)+1)//2)),(240,242,245))
            for i,tile in enumerate(collection):sheet.paste(tile,((i%2)*width,(i//2)*height))
            sheet.save(root/(name+'.jpg'),quality=94)
    summary=dict(inputs=len(records),final_images=sum(r['final_count'] for r in records),
        groups={c:dict(inputs=sum(r['cohort']==c for r in records),selected=sum(r['cohort']==c and r['selection']=='selected' for r in records),
            complete=sum(r['cohort']==c and r['status']=='完整输出' for r in records)) for c in dict.fromkeys(r['cohort'] for r in records)},
        records=records,interpretation='Completion is not a perceptual quality score. Former evaluation pictures are now development data. No paired after-image ground truth.')
    (root/'visual_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>香肠取食 · 统一材质重建</title>
<style>body{font:16px system-ui;color:#152134;background:#f2f5f8;max-width:1600px;margin:28px auto;padding:0 20px}h1{font-size:30px}section{background:white;border-radius:12px;padding:18px;margin:22px 0}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}figure{margin:0}img{width:100%;aspect-ratio:4/3;object-fit:contain;background:#fafbfc}figcaption{padding:7px 0;font-size:14px}h2{font-size:17px}.note{padding:18px;background:#e3edff;border-radius:12px}button{padding:10px 20px;margin:12px 8px 0 0;border:0;border-radius:8px;background:#1f4a76;color:white;cursor:pointer}pre{white-space:pre-wrap}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<h1>整批取食：紧凑选口、独立勺面与食物材质</h1>
<div class="note">视觉目标：原位置减少；第一口由斜勺承托；没有额外手或食物；勺头完整入框；曝光、清晰度和接缝协调。<br>所有图使用同一套选口、姿态搜索和细化参数。全图阶段固定 seed 11，局部阶段固定展示 seed 11 和 23。21 张真实照片全部保留，均已用于视觉开发。整件和切取由统一规则决定，食物与勺面先分层构造，再参考真实照片共同融合光照；原位置独立修补。完成输出不等同于视觉合格；低置信度识别会单独标注。</div>
<button onclick="mode('full')">看完整场景</button><button onclick="mode('crop')">看食物与勺头局部</button><button onclick="mode('gap')">看原位置是否减少</button><button onclick="large()">两个结果放大并排</button>
<p><a href="policy.json">统一参数</a> · <a href="visual_summary.json">完整记录</a> · <a href="experiment_notes.json">实验说明</a> · <a href="both_seeds.jpg">两个种子的局部总览</a></p>'''
    if assessment:
        page+='<p>'+html.escape(assessment.get('interpretation_zh',''))+' <a href="visual_acceptance.json">逐图视觉记录</a> · <a href="gpu_bundle.tar.gz">可重跑代码与输入包</a></p>'
    page+='<pre>'+html.escape(json.dumps(summary['groups'],ensure_ascii=False))+'</pre>'+''.join(cards)
    page+='<script>function mode(key){document.querySelectorAll("img[data-full]").forEach(im=>im.src=im.dataset[key]);}let onlyFinal=false;function large(){onlyFinal=!onlyFinal;document.querySelectorAll("figure[data-stage=context]").forEach(f=>f.style.display=onlyFinal?"none":"");document.querySelectorAll(".grid").forEach(g=>g.style.gridTemplateColumns=onlyFinal?"repeat(2,1fr)":"");}</script></html>'
    (root/'index.html').write_text(page,encoding='utf-8');print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=False))


if __name__=='__main__':main()
