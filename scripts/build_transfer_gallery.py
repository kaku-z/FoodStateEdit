"""Publish traceable evidence for the requested combinations without altering generation."""
import hashlib
import json
import sys
import shutil
import subprocess
import csv
from pathlib import Path
import numpy as np
import cv2

from benchmark_pickups import BASE,TOOLS,SCENES
from prepare_pickup_ltx import OUT,read,save,sha

NAMES=dict(potato='土豆角',broccoli='西兰花',pineapple='菠萝',roast='烤土豆',chicken='酱汁鸡肉',sausage='香肠')
TYPE=dict(fork='叉取',chopsticks='筷夹',spoon='勺托')


def copy(p,out):
    assert p.is_file() and not out.exists(),p
    out.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,out)
    assert sha(out)==sha(p)


def inspect_movie(p,w,h):
    cap=cv2.VideoCapture(str(p))
    assert cap.isOpened() and cap.get(5)==24.
    for frame in range(65):
        ok,img=cap.read()
        assert ok and img.shape==(h,w,3),(p,frame)
    assert cap.read()[0] is False
    cap.release()


def label(reason):
    known=[
        ('no full bowl position clears','勺碗碰邻食'),
        ('neighbour_during_press','筷子合拢时碰邻食'),
        ('whole item exceeds','超出勺口'),
        ('no collision-free coarse jaw','夹点碰到邻食'),
        ('no closed jaw pair','无法两侧接触'),
        ('no valid chopsticks','没有可行夹点'),
        ('no balanced grip','夹持受力不足'),
        ('no feasible wrist','无可行撤离曲线'),
        ('no visible endpoint','无可行撤离终点'),
        ('no low contact','勺沿入底失败'),
        ('no endpoint clears','终点遮挡'),
        ('spoon path with initial','勺碗不能完整承托'),
        ('no right-hand exit','柄端无法从右侧出画'),
        ('source still occluded','末帧源区被挡住')]
    for probe,word in known:
        if probe in reason:
            return word
    raise AssertionError(reason[-350:])


def measurements(grid,q,entry):
    run=grid/q['id']
    text=(grid/(q['id']+'.log')).read_text(encoding='utf-8')
    if q['exit_code']:
        assert not (run/'complete.json').exists() and 'Traceback' in text
        end=text.strip().splitlines()[-1]
        if (run/'solid_support.json').is_file():
            info=read(run/'solid_support.json')['stats']
            if info['unsupported']>0:
                entry.update(reason='勺托支撑不足',note='滑入过程有 %d/%d 个采样时刻，重心投影超出近接触点的凸包。'%(info['unsupported'],info['samples']))
                return
        entry.update(reason=label(end),note=end[:230])
        return
    info=read(run/'complete.json')
    assert info['relative_volume_error']<1.e-8 and info['mean_delta_l1']>0
    a=info['radiance']['surfaces']
    assert a['side']['local_delta_l1']>0
    v=np.load(run/'control.npz')
    labels=v['labels']
    assert labels.shape==(65,480,640)
    source=labels[0]==1
    assert not labels[-1,source].any()
    entry.update(reason='',note='',geometry=dict(height=info['lift']['height'],visible=info['lift']['visibility'],
          error=info['relative_volume_error'],samples=a['side']['nonzero'],wall_delta=a['side']['local_delta_l1'],
          source_delta=a['source']['delta_l1'],coating=a['source']['coating'],
          start_pixels=int(source.sum()),end_pixels=int((labels[-1]==1).sum())))


def publish(grid,pack,job,dest,notes):
    dest.mkdir()
    library=Path(__file__).parent/'transfer_gallery'
    inputs=OUT/pack
    run=OUT/job
    meta=read(inputs/'protocol.json')
    log=read(grid/'all_attempts.json')
    roster=read(inputs/'requests.json')
    settings=read(run/'settings.json')
    attempts=read(run/'finished.json')
    observations=read(BASE/notes)
    assert sha(grid/'protocol.json')==roster['grid_sha'] and sha(grid/'all_attempts.json')==meta['attempts_sha256']
    assert sha(inputs/'requests.json')==meta['request_sha256'] and sha(inputs/'protocol.json')==settings['protocol_sha256']
    assert settings['project_hooks']==[] and len(attempts)==18+meta['paired'] and settings['seed']==11
    assert set(observations)=={x['id'] for x in roster['requests']}
    published=[]
    for request,spec,q in zip(roster['requests'],meta['cases'],log['rows'],strict=True):
        key=request['id']
        assert key==spec['key']==q['id']
        dst=dest/'media'/key
        p=inputs/key
        assert spec['prompt']==request['prompt'] and spec['first_sha256']==sha(p/'first.png')
        entry=dict(id=key,scene=q['name'],tool=q['tool'],prompt=spec['prompt'],ok=not q['exit_code'],
                   observation=observations[key],files={})
        clip=BASE/q['group']/'inputs'/q['name']/'scene.npz'
        x=np.load(clip)
        assert hashlib.sha256(x['photo'].tobytes()).hexdigest()==request['photo_sha']
        copy(p/'first.png',dst/'photo.png')
        # Marker for inspection only. The image sent to the model has no marker.
        img=x['photo'].copy()
        contours,_=cv2.findContours(x['target'].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        assert contours
        cv2.drawContours(img,contours,-1,(11,27,39),5,cv2.LINE_AA)
        cv2.drawContours(img,contours,-1,(139,255,220),2,cv2.LINE_AA)
        assert cv2.imwrite(str(dst/'target.png'),img[...,::-1])
        measurements(grid,q,entry)
        if entry['ok']:
            stamp=spec['control']
            control=p/stamp['file']
            assert sha(control)==stamp['sha256']
            # Lossless libx264rgb 4:4:4 RGB layout is converted only for browser
            # playback. Both generated clips below remain exactly as decoded.
            subprocess.run(['ffmpeg','-loglevel','error','-n','-i',str(control),'-an','-threads','2',
                       '-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-movflags','+faststart',str(dst/'plan.mp4')],check=True)
            inspect_movie(dst/'plan.mp4',768,576)
            entry['files']['plan']='media/'+key+'/plan.mp4'
            pair=('image_only','planned')
        else:
            pair=('image_only',)
            assert not (run/'planned'/key).exists()
        for arm in pair:
            folder=run/arm/key/'11'
            raw=folder/'raw.mp4'
            r=read(folder/'complete.json')
            assert r in attempts and r['arm']==arm and r['case']==key and r['seed']==11
            assert r['first_sha256']==spec['first_sha256'] and r['prompt']==request['prompt']
            assert r['layout_sha256']==([spec['control']['sha256']] if arm=='planned' else [])
            assert r['raw_sha256']==sha(raw)
            inspect_movie(raw,768,576)
            copy(raw,dst/(arm+'.mp4'))
            entry['files'][arm]='media/'+key+'/'+arm+'.mp4'
        published.append(entry)
    payload=dict(rows=published,tools=TYPE,photos=NAMES,n=meta['paired'])
    save(dest/'matrix.json',payload)
    with (dest/'matrix.csv').open('x',encoding='utf-8-sig',newline='') as f:
        table=csv.writer(f)
        table.writerow(['开发照片','餐具','规划返回完整序列','阻塞','观察（AI）','无布局结果','有布局结果'])
        for v in published:
            row=[NAMES[v['scene']],TYPE[v['tool']],int(v['ok']),v['reason'],v['observation'],v['files']['image_only']]
            table.writerow(row+[v['files']['planned'] if v['ok'] else '未生成'])
    src=(library/'index.html').read_text(encoding='utf8')
    assert src.count('@@RECORDS@@')==1
    src=src.replace('@@RECORDS@@',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (dest/'index.html').write_text(src,encoding='utf8')
    save(dest/'sha256.json',{p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()})
    print(len(published),'cells',len(attempts),'decoded and hashed; complete pairs',meta['paired'])


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    _,grid,pack,job,name,notes=sys.argv
    publish(BASE/grid,pack,job,BASE/name,notes)
