"""Freeze a metadata-only, day-separated Nutrition5k category cohort."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import urllib.error
import urllib.request
from PIL import Image

BASE = 'https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/'


def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--category',default='sausage')
    p.add_argument('--count',type=int,default=16);p.add_argument('--dev-count',type=int,default=4)
    p.add_argument('--exclude-manifest',type=Path,action='append',default=[])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    used=set()
    for f in a.metadata.parent.glob('nutrition5k*/selected_manifest.json'):
        for r in json.loads(f.read_text()).get('selected',[]):
            used.update([r.get('source_after_addition'),r.get('target_before_addition')])
    excluded_days=set()
    for manifest in a.exclude_manifest:
        for row in json.loads(manifest.read_text())['cases']:
            used.add(row['id']);excluded_days.add(row['day'])
    rows=[]
    for f in sorted(a.metadata.glob('dish_metadata*.csv')):
        for r in csv.reader(f.open()):
            names=[r[i+1] for i in range(6,len(r)-1,7)]
            if a.category in names and r[0] not in used and int(r[0][5:])//86400 not in excluded_days:
                rows.append(dict(id=r[0],ingredients=names,day=int(r[0][5:])//86400))
    rows.sort(key=lambda r:hashlib.sha256(('category-bite-v1:'+r['id']).encode()).hexdigest())
    days=set();pool=[]
    for r in rows:
        if r['day'] not in days:pool.append(r);days.add(r['day'])
    (a.output/'candidate_pool.json').write_text(json.dumps(dict(category=a.category,
        selection='SHA256 order; one photograph per UTC day; exclude prior Nutrition5k paired manifests; availability only',
        candidates=pool),indent=2))
    def fetch(r):
        url=BASE+'imagery/realsense_overhead/'+r['id']+'/rgb.png'
        try:
            data=urllib.request.urlopen(url,timeout=45).read()
        except urllib.error.HTTPError as exc:
            if exc.code==404:return None
            raise
        return r,data,url
    chosen=[]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for start in range(0,len(pool),8):
            for result in ex.map(fetch,pool[start:start+8]):
                if result is None or len(chosen)>=a.count:continue
                r,data,url=result;folder=a.output/'inputs'/r['id'];folder.mkdir(parents=True,exist_ok=True)
                photo=Image.open(io.BytesIO(data)).convert('RGB');photo.save(folder/'before.png')
                chosen.append(dict(**r,category=a.category,split='development' if len(chosen)<a.dev_count else 'evaluation',
                    input='inputs/'+r['id']+'/before.png',source_url=url,download_sha256=hashlib.sha256(data).hexdigest(),
                    rgb_sha256=hashlib.sha256(photo.tobytes()).hexdigest(),size=list(photo.size)))
            if len(chosen)>=a.count:break
    manifest=dict(dataset='Nutrition5k',source='https://github.com/google-research-datasets/Nutrition5k',license='CC BY 4.0',
        category=a.category,after_images_used=False,selection_frozen_before_segmentation=True,
        independence='Distinct dish IDs and UTC days; same capture rig/domain, not cross-domain validation',
        prior_use='Excluded published local Nutrition5k pair manifests; no claim of exclusion from foundation-model training',
        cases=chosen)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(downloaded=len(chosen),development=sum(r['split']=='development' for r in chosen),
        evaluation=sum(r['split']=='evaluation' for r in chosen))),flush=True)


if __name__=='__main__':main()
