"""Merge a shared observation stage and re-run the same selection rule."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from category_bite_policy import select_instance,OutsideScope


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--tree',required=True);a=p.parse_args()
    policy=json.loads((a.root/'policy.json').read_text())
    for row in json.loads((a.root/'manifest.json').read_text())['cases']:
        origin=a.root/a.tree/row['id'];folder=a.root/'context'/row['id']
        if not (origin/'sausage_instances.npz').exists():continue
        for name in ['sausage_instances.npz','sausage.png','plate.png','food.png']:
            if (origin/name).exists():shutil.copy2(origin/name,folder/name)
        read=lambda n:np.asarray(Image.open(folder/(n+'.png')).convert('L'))>127
        food=read('food')|read('sausage');Image.fromarray(np.uint8(food)*255).save(folder/'food.png')
        bank=np.load(folder/'sausage_instances.npz')
        try:mask,record=select_instance(bank['masks'],bank['scores'],read('plate'),food,policy)
        except OutsideScope as exc:mask=None;record=dict(status='outside_scope',reason=str(exc))
        if mask is not None:Image.fromarray(np.uint8(mask)*255).save(folder/'selected.png')
        record.update(case=row['id'],split=row['split'],input_only=True,category=policy['category'],observation_stage=a.tree)
        if (origin/'selection.json').exists():
            observation=json.loads((origin/'selection.json').read_text())
            for key in ['observation_scores','observation_origins','note']:
                if key in observation:record[key]=observation[key]
        (folder/'selection.json').write_text(json.dumps(record,indent=2));print(row['id'],record['status'],flush=True)


if __name__=='__main__':main()
