"""Local evidence gallery including unsupported/failed cases, without filtering."""
import argparse,html,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    rows=json.loads((root/'manifest.json').read_text())['cases'];cards=[];summary=[]
    for row in rows:
        case=row['id'];run=root/'runs'/case
        load=lambda f:json.loads(f.read_text()) if f.exists() else {}
        policy=load(run/'policy.json') or load(root/'plans'/case/'policy.json');status=load(run/'run_status.json');selection=load(run/'context'/case/'selection.json')
        metrics=load(run/'measurements/summary.json');runtime=load(run/'logs/resident.json')
        images=[('原图',root/row['input']),('取口区域',run/'context'/case/'selected.png'),('几何条件',run/'cases'/case/'proxy.png')]
        for seed in [11,23]:
            images.append((f'生成结果 · {seed}',run/policy.get('final_tree','joint_final')/case/policy.get('detail',{}).get('variant','qwen_surface')/f'sigma{policy.get("detail",{}).get("sigma",.95):g}_seed{seed}'/'final.png'))
        figures=''.join(f'<figure><figcaption>{label}</figcaption>'+ (f'<img loading="lazy" src="{path.relative_to(root).as_posix()}">' if path.exists() else '<div class="missing">尚无输出</div>')+'</figure>' for label,path in images)
        record=dict(case=case,split=row['split'],selection_cohort=row['cohort'],actual_food=policy.get('food_name'),actual_material=policy.get('material'),status=status.get('status','pending'),reason=status.get('reason',status.get('error')),action=selection.get('action'),metrics=metrics,resident_seconds=runtime.get('seconds'),model_loads=len(runtime.get('model_loads',[])))
        summary.append(record)
        cards.append(f'<article><h2>{case} · {html.escape(str(record["actual_food"]))}</h2><p>{row["split"]} · {record["actual_material"]} · {record["action"]} · {record["status"]}</p><div class="images">{figures}</div><details><summary>测量与运行信息</summary><pre>{html.escape(json.dumps(record,ensure_ascii=False,indent=2))}</pre></details></article>')
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    header='''<!doctype html><meta charset="utf-8"><title>Material transfer experiment</title><style>body{font:15px system-ui;background:#eff1ec;color:#243d37;margin:28px}h1{font-size:30px}article{background:white;padding:20px;margin:20px 0;border-radius:12px}.images{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}figure{margin:0}img{width:100%;height:260px;object-fit:contain;background:#f5f5f2}figcaption{margin-bottom:8px}pre{white-space:pre-wrap}.missing{height:260px;background:#eee;display:grid;place-items:center}</style><h1>跨品类取食实验</h1><p>预先固定 23 张 FoodSeg103 图片；开发集用于调整，测试集保留全部失败与不支持项。选取品类标签仅用于抽样，运行只使用 RGB。实际被选中的食物可能与抽样标签不同。</p><p>几何条件是推断；SAM 测量不等于视觉合格，也不是真实的取食后照片。</p>'''
    (root/'index.html').write_text(header+''.join(cards),encoding='utf-8')
    print(json.dumps(dict(cases=len(rows),complete=sum(r['status']=='complete' for r in summary))))


if __name__=='__main__':main()
