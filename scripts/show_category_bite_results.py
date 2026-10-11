"""Report every frozen input, both fixed seeds and explicit scope failures."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    manifest=json.loads((root/'manifest.json').read_text());policy=json.loads((root/'policy.json').read_text())
    records=[];sections=[];tiles=[]
    def picture(path,label):
        return '<figure><img loading="lazy" src="'+html.escape(path.as_posix())+'"><figcaption>'+html.escape(label)+'</figcaption></figure>'
    for row in manifest['cases']:
        case=row['id'];context=root/'context'/case;folder=root/'cases'/case
        record=dict(id=case,split=row['split']);source=Image.open(root/row['input']).convert('RGB')
        selection=json.loads((context/'selection.json').read_text()) if (context/'selection.json').exists() else {'status':'pending'}
        record['selection']=selection['status'];record['reason']=selection.get('reason')
        elements=picture(Path(row['input']),'原始真实照片')
        if (context/'selected.png').exists():
            m=np.asarray(Image.open(context/'selected.png'))>127;rgb=np.array(source);rgb[m]=.6*rgb[m]+.4*np.array([20,240,80])
            preview=context/'selected_preview.jpg';Image.fromarray(rgb).save(preview)
            elements+=picture(preview.relative_to(root),'自动选口；没有手工坐标')
        record['outputs']=[];first=None
        output_seeds=policy.get('detail_seeds',policy['seeds']) if 'detail' in policy else policy['seeds']
        for seed in output_seeds:
            if 'detail' in policy:
                detail=policy['detail'];path=root/policy.get('final_tree','material_final' if policy.get('material_finish') else 'detail_final')/case/detail['variant']/f'sigma{detail["sigma"]:g}_seed{seed}'/'final.png'
            else:path=folder/'final'/f'qwen_category_sigma{policy["fusion_sigma"]:g}_seed{seed}'/'final.png'
            if path.exists():
                record['outputs'].append(str(path.relative_to(root)));elements+=picture(path.relative_to(root),f'固定 seed {seed}')
                if first is None:first=Image.open(path).convert('RGB')
        if (folder/'geometry.json').exists():
            geometry=json.loads((folder/'geometry.json').read_text());record['proxy_contact']=geometry['spoon']['contact_diagnostics']
            record['pose_search']=geometry['placement'].get('search')
        record['execution']='complete' if len(record['outputs'])==len(output_seeds) else ('not_applicable' if selection['status']=='outside_scope' else 'pending')
        sections.append('<section><h2>'+html.escape(case)+' · '+row['split']+' · '+record['execution']+'</h2><div class="images">'+elements+'</div><p>'+html.escape(record.get('reason') or '')+'</p></section>')
        if first is not None and row['split']=='evaluation':
            tile=Image.new('RGB',(640,265),'white');draw=ImageDraw.Draw(tile)
            for j,im in enumerate([source,first]):
                im=im.copy();im.thumbnail((320,240));tile.paste(im,(j*320,22))
            draw.text((8,4),case+' | input / fixed seed 11',fill='black');tiles.append(tile)
        records.append(record)
    summary=dict(total=len(records),category=policy['category'],per_image_overrides=False,after_images_used=False,
        by_split={s:dict(total=sum(r['split']==s for r in records),selected=sum(r['split']==s and r['selection']=='selected' for r in records),
            complete=sum(r['split']==s and r['execution']=='complete' for r in records)) for s in ['development','evaluation']},
        rendered_outputs=sum(len(r['outputs']) for r in records),quality='No paired after-photo ground truth or independent perceptual assessment; execution coverage is not a realism success rate',records=records)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    if tiles:
        sheet=Image.new('RGB',(1280,265*((len(tiles)+1)//2)),(238,240,244))
        for i,tile in enumerate(tiles):sheet.paste(tile,((i%2)*640,(i//2)*265))
        sheet.save(root/'evaluation_contact_sheet.jpg')
    stats=json.dumps(summary['by_split'],ensure_ascii=False)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>香肠品类 · 自动取食实验</title>
<style>body{font:16px system-ui;background:#f3f5f8;color:#182434;max-width:1600px;margin:32px auto;padding:0 22px}h1{font-size:30px}section{background:white;padding:20px;margin:22px 0;border-radius:12px}.images{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}figure{margin:0}img{width:100%}figcaption{padding:8px;font-size:14px}pre{white-space:pre-wrap}h2{font-size:18px}.note{padding:20px;background:#e5edff;border-radius:12px}</style>
<h1>同一品类，一套参数：自动选口 → 3D 承托 → 照片融合</h1>
<div class="note">本页保留全部冻结输入和两个固定种子。适用范围：盘中香肠块或边缘切取的一口。统一类别词组、曝光归一化与盘面裁剪用于识别；过大的实例自动选择边缘一口。没有为图片编号设置坐标、厚度或提示词。<br>数据角色见图片名单；已经用于调试的图片不能作为独立测试。照片来自同一数据集和拍摄设备。完成输出 ≠ 视觉合格，不构成所有香肠图片的通用成功率。</div>'''
    page+='<p>模型：SAM3、MoGe、Big-LaMa、Qwen-Image 2.1 + 深度控制。没有重新训练。</p><pre>'+html.escape(stats)+'</pre>'
    page+='<p><a href="policy.json">统一配置</a> · <a href="manifest.json">冻结图片名单与来源</a> · <a href="summary.json">完整执行记录</a></p>'+''.join(sections)+'</html>'
    (root/'index.html').write_text(page,encoding='utf-8');print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)


if __name__=='__main__':main()
