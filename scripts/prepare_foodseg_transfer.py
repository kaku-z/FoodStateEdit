"""Freeze cross-dataset RGB inputs before running any editor. Labels stay evaluation-only."""
import argparse, hashlib, io, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from PIL import Image, ImageOps

DATASET = 'EduardoPacheco/FoodSeg103'
GROUPS = {'sausage':49, 'potato':70, 'broccoli':87, 'dumpling':63,
          'egg':24, 'tofu':68, 'rice':66, 'noodles':65}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for offset in range(0,600,100):
        r=requests.get('https://datasets-server.huggingface.co/rows',params=dict(dataset=DATASET,config='default',split='validation',offset=offset,length=100),timeout=60)
        r.raise_for_status();rows.extend(r.json()['rows'])
    used=set();chosen=[]
    for category,label in GROUPS.items():
        eligible=[r for r in rows if label in r['row']['classes_on_image']]
        eligible.sort(key=lambda r:hashlib.sha256(('material-transfer-20261011:'+str(r['row']['id'])).encode()).hexdigest())
        selected=[]
        for r in eligible:
            if r['row']['id'] in used:continue
            selected.append(r);used.add(r['row']['id'])
            if len(selected)==3:break
        for i,r in enumerate(selected):chosen.append(dict(category=category,label=label,role='development' if i==0 else 'evaluation',**r))
    (a.output/'frozen_pool.json').write_text(json.dumps(chosen,indent=2))
    def fetch(row):
        item=row['row'];case='foodseg_'+str(item['id']);folder=a.output/'inputs'/case;folder.mkdir(parents=True,exist_ok=True)
        response=requests.get(item['image']['src'],timeout=60);response.raise_for_status();data=response.content
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB');scale=min(1,640/max(im.size))
        size=tuple(max(32,round(v*scale/32)*32) for v in im.size);im.resize(size,Image.Resampling.LANCZOS).save(folder/'before.png')
        # Annotation masks are never supplied to observation, routing or geometry.
        annotation=requests.get(item['label']['src'],timeout=60);annotation.raise_for_status()
        labels=a.output/'evaluation_annotations';labels.mkdir(exist_ok=True)
        Image.open(io.BytesIO(annotation.content)).save(labels/(case+'.png'))
        return dict(id=case,input='inputs/'+case+'/before.png',split=row['role'],cohort=row['category'],
                    source_dataset=DATASET,source_split='validation',source_row=row['row_idx'],
                    source_id=item['id'],input_sha256=hashlib.sha256(data).hexdigest(),size=size,
                    annotation_use='Evaluation only; not model input',after_photo_used=False)
    with ThreadPoolExecutor(max_workers=6) as pool:cases=list(pool.map(fetch,chosen))
    manifest=dict(dataset=DATASET,source='https://github.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1',
                  source_revision='34e1208e14bc3595d544fc8c3f3c6673253fd9ef',cases=cases,
                  selection='Hash order stratified by ingredient labels; images not inspected before freezing',
                  protocol='One development and two evaluation images per available cohort; no outcome-based exclusions',
                  exclusion='Different source dataset from the prior Nutrition5k cohort; foundation-model training overlap unknown')
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'cases':len(cases),'cohorts':GROUPS}))


if __name__=='__main__':main()
