"""Independently reload and check all archived source interventions before releasing either arm."""
from ablation_source_run import ARMS, DEST, REF, ROOT, Path, os, sys, read, save, sha, stamp
for prefix in ('OMP','MKL','OPENBLAS','NUMBA','BLIS','NUMEXPR'):
    os.environ[prefix+'_NUM_THREADS']='1'
import csv, hashlib, shutil, traceback
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FRAMES=(36,48,64)
SHAPE=(65,480,640,3)
SCRIPT=Path(__file__).resolve()


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def copy_new(src,dst):
    with src.open('rb') as f, dst.open('xb') as g:
        shutil.copyfileobj(f,g)
    assert sha(src)==sha(dst)


def roster(protocol,tags):
    failures=[]
    winners={}
    for tag in tags:
        assert tag.isalnum()
        attempt=DEST/'attempts'/tag
        meta=read(attempt/'inputs.json')
        assert meta['lock']==sha(DEST/'lock.json')
        assert all(sha(attempt/(name+'.txt'))==h for name,h in meta['code'].items())
        rows=read(attempt/'outcomes.json')
        assert [r['key'] for r in rows]==meta['keys']
        for r in rows:
            key=r['key']
            assert read(attempt/(key+'.exit.json'))==r and sha(attempt/(key+'.log'))==r['log']
            if r['exit_code']!=0:
                failures.append(dict(attempt=tag,**r))
            else:
                assert key not in winners,('multiple successful attempts for',key)
                assert sha(attempt/key/'summary.json')==r['summary']
                winners[key]=attempt/key
    assert winners.keys()=={r['key'] for r in protocol['cases']}
    return winners,failures


def decode(folder,expected):
    receipt=read(folder/'complete.json')
    p=folder/'control.npz'
    assert sha(p)==receipt['control_sha256']==expected
    with np.load(p,allow_pickle=False) as d:
        assert set(d.files)=={'xor','labels'}
        x,lab=d['xor'],d['labels']
    assert x.shape==SHAPE and lab.shape==SHAPE[:3] and x.dtype==lab.dtype==np.uint8
    np.bitwise_xor.accumulate(x,axis=0,out=x)
    return x,lab,receipt


def verify_case(row,folder):
    key=row['key']
    result=read(folder/'summary.json')
    assert result['key']==key and result['full_match']==result['prior_match']==result['labels_equal']==65
    assert result['lock']==sha(DEST/'lock.json') and result['replay']==sha(folder/'replay.json')
    static=read(folder/'receiver.json')
    assert static==result['receiver'] and static['gain']==row['gain']
    assert (static['full_sha256']==static['bed_sha256'])==static['angular_inactive']==(static['actual_bed_l1']==0.)
    assert (static['full_sha256']==static['old_sha256'])==(static['actual_old_l1']==0.)
    full,labels,rec=decode(REF/key,row['control'])
    motion=Path(row['job']['carry'])/'motion.npz'
    assert sha(motion)==rec['pose_sha256']==row['motion']
    src=Path(row['job']['src'])
    assert all(sha(src/n)==h for n,h in row['request'].items())
    with np.load(src/'scene.npz',allow_pickle=False) as x:
        assert np.array_equal(full[0],x['photo'])
        mask=x['target']
    assert mask.dtype==bool and np.array_equal(mask,labels[0])
    replay=read(folder/'replay.json')
    assert replay['labels_sha256']==digest(labels) and replay['mask_sha256']==digest(mask)
    assert replay['sha256_full']==row['control'] and replay['sha256_carry']==row['carry']
    assert len(replay['frames'])==65 and all(x['num_threads']==1 for x in replay['threads'])
    cut=mask&(labels==0)
    assert np.array_equal(cut[64],mask) and cut.sum((1,2)).tolist()==rec['exposed']
    cut[:29]=False
    errors=[]
    for i,r in enumerate(replay['frames']):
        assert r['frame']==i and r['matched'] and r['labels_equal']
        if i<29:
            assert r['origin']=='inherited_carry'
        else:
            assert r['origin']=='coupled1_pose'
            assert r['image_sha256']==digest(full[i]) and r['open_mask_sha256']==digest(cut[i])
            expected=[i*.5]+([i*.5+t*.12*np.sqrt(.6) for t in (-1,1)] if i<63 else [])
            assert r['times12']==expected and r['pose_error']<1.e-8
            errors.append(r['pose_error'])
    assert [r['native_check'] for r in replay['frames'] if 'native_check' in r]==['full','no_ambient']
    late=cut[48:]
    per_arm={}
    frames={f:[full[0],full[f]] for f in FRAMES}
    for arm in ARMS:
        meta=result['arms'][arm]
        if not meta['active']:
            assert arm=='no_ambient' and static['full_sha256']==static['old_sha256']
            assert meta==read(folder/arm/'inactive.json') and not (folder/arm/'control.npz').exists()
            per_arm[arm]=meta
            for i in FRAMES:
                frames[i].append(full[i])
            continue
        x,m,obj=decode(folder/arm,meta['control_sha256'])
        assert np.array_equal(labels,m) and np.array_equal(full[:29],x[:29])
        assert obj['prior_sha256']==rec['control_sha256'] and obj['carry_sha256']==row['carry']
        assert all(obj[k]==rec[k] for k in ('tool','binding','request','relative_volume_error','orientation',
                     'pose_sha256','rotation_eta','time_eta','maxima','original_pixels','exposed','parent'))
        assert not obj['receiver']['ambient_enabled'] and obj['receiver']['method']==arm
        if arm=='no_ambient':
            assert obj['control_sha256']==row['carry']==sha(Path(row['job']['carry'])/'control.npz')
        d=abs(x.astype(np.int16)-full)
        changed=d.any(3)
        assert not changed[~cut].any() and not changed[labels!=0].any() and not changed[:,~mask].any()
        assert changed.sum((1,2)).tolist()==meta['changed']==obj['changed']
        assert d.mean()==meta['mean_delta_l1']==obj['mean_delta_l1']>0.
        assert d[changed].mean()==obj['active_delta_l1']>0.
        assert int(changed.sum())==meta['changed_pixels']
        assert len(obj['rows'])==65 and int(changed[-1].sum())>0
        zero=Counter()
        for i,v in enumerate(obj['rows']):
            assert i==v['frame'] and v['changed']==obj['changed'][i] and v['allowed']==int(cut[i].sum())
            assert v['outside_target']==v['foreground']==0
            assert v['delta_l1']==float(d[i].mean()) and v['delta_l1_target']==float(d[i,mask].mean())
            assert v['delta_l1_visible']==(float(d[i,cut[i]].mean()) if cut[i].any() else None)
            assert int(d[i].max())==v['max_delta'] and (v['changed']==0)==bool(v['zero_reason'])
            levels=[v[k] for k in ('allowed','clean_changes','background_changes','sensor_changes','changed')]
            assert levels==sorted(levels,reverse=True)
            if v['zero_reason']:
                zero[v['zero_reason']]+=1
        assert zero['inherited_f0_f28']==29
        assert meta['active_frames']==65-sum(zero.values())
        assert meta['positive_first_frame']==int(np.where(changed.any((1,2)))[0][0])
        assert meta['final_delta_l1']==float(d[64,mask].mean())
        assert meta['target_delta_l1']==float(d[:,mask].mean())
        last_photo_error=abs(x[64,mask].astype(np.int16)-full[0,mask])
        assert last_photo_error.shape==(int(mask.sum()),3)
        info=dict(meta)
        del info['changed']
        info.update(zero_frames=dict(zero),matching_rgb_frames=int((~changed.any((1,2))).sum()),
                    common_visible=int(cut.sum()),late_visible=int(late.sum()),
                    visible_l1=float(d[cut].mean()),late_visible_l1=float(d[48:][late].mean()),
                    photo_l1_final_target=float(last_photo_error.mean()),
                    photo_exact_pixels_final_target=int((last_photo_error==0).all(1).sum()),
                    released_mask_sha256=digest(cut),receipt_sha256=sha(folder/arm/'complete.json'))
        per_arm[arm]=info
        for i in FRAMES:
            frames[i].append(x[i].copy())
        del x,m,d,changed
    assert len({v['control_sha256'] for v in per_arm.values() if v['active']})==sum(v['active'] for v in per_arm.values())
    x,y,w,h=result['crop']
    for i in FRAMES:
        with Image.open(folder/('f%d.png'%i)) as preview:
            assert np.array_equal(np.array(preview),np.hstack([a[y:y+h,x:x+w] for a in frames[i]]))
    return dict(key=key,source=folder.relative_to(DEST).as_posix(),full=row['control'],carry=row['carry'],
                motion=row['motion'],photo_sha256=digest(full[0]),labels_sha256=digest(labels),mask_sha256=digest(mask),
                full_photo_l1_final_target=float(abs(full[64,mask].astype(np.int16)-full[0,mask]).mean()),
                max_pose_error=max(errors),mask_size=int(mask.sum()),ambient_gain=static['gain'],
                angular_inactive=static['angular_inactive'],bed_delta=static['actual_bed_l1'],
                full_to_original_clean_l1=static['actual_old_l1'],arms=per_arm)


def table(path,records):
    fields=('key','arm','ambient_gain','angular_inactive','bed_delta','full_to_original_clean_l1',
            'mask_size','active','active_frames','positive_first_frame','matching_rgb_frames','common_visible','late_visible',
            'changed_pixels','mean_delta_l1','active_delta_l1','target_delta_l1','visible_l1','late_visible_l1',
            'final_delta_l1','full_photo_l1_final_target','photo_l1_final_target','photo_exact_pixels_final_target',
            'outside_target','foreground_changes','labels_identical','control_sha256','prior_sha256')
    with path.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for record in records.values():
            for name,arm in record['arms'].items():
                x=dict(record,**arm,**({} if arm['active'] else dict(arm=name)))
                writer.writerow({k:x[k] if k in x else '' for k in fields})


def sheet(folder,records,i):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    names=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    step,gap,left=198,7,185
    width,height=left+4*(step+gap),66+len(records)*(step+gap)
    canvas=Image.new('RGB',(width,height),'#f7f6f1')
    draw=ImageDraw.Draw(canvas)
    draw.text((14,20),'f%d'%i,font=font,fill='#173d44')
    for j,label in enumerate(('原始照片','联合控制','关闭新增补全','原物照片作底')):
        draw.text((left+j*(step+gap),20),label,font=font,fill='#173d44')
    for idx,(key,r) in enumerate(records.items()):
        top=63+idx*(step+gap)
        draw.text((12,top+12),key,font=names,fill='#173d44')
        with Image.open(DEST/r['source']/('f%d.png'%i)) as src:
            w,h=src.size
            assert w==4*h
            for j in range(4):
                box=(j*h,0,j*h+h,h)
                crop=src.crop(box).resize((step,step),Image.Resampling.LANCZOS)
                canvas.paste(crop,(left+j*(step+gap),top))
    canvas.save(folder/('f%d.png'%i))


def publish(tag,tags):
    assert tag.isalnum() and tags
    audit=DEST/'audits'/tag
    audit.mkdir(parents=True)
    copy_new(SCRIPT,audit/'script.py.txt')
    save(audit/'start.json',dict(utc=stamp(),script=sha(SCRIPT),tags=tags,lock=sha(DEST/'lock.json')))
    try:
        protocol=read(DEST/'lock.json')
        assert all(sha(ROOT/p)==h for p,h in protocol['checked'].items())
        winners,failed=roster(protocol,tags)
        records={}
        for item in protocol['cases']:
            key=item['key']
            records[key]=v=verify_case(item,winners[key])
            save(audit/(key+'.json'),v)
            print(key,v['angular_inactive'],[(a,x['active'],x['mean_delta_l1'] if x['active'] else x['reason'])
                         for a,x in v['arms'].items()],flush=True)
        assert len(records)==10 and len({x['photo_sha256'] for x in records.values()})==6
        table(audit/'paired.csv',records)
        for i in FRAMES:
            sheet(audit,records,i)
        assert all(sha(ROOT/p)==h for p,h in protocol['checked'].items())
        assert not any((DEST/n).exists() for n in (*ARMS,'summary.json','paired.csv','failures.json'))
        for name in ARMS:
            dest=DEST/name
            dest.mkdir()
            cases={}
            for key,r in records.items():
                source=winners[key]/name
                out=dest/key
                out.mkdir()
                cases[key]=meta=r['arms'][name]
                if meta['active']:
                    for f in ('control.npz','complete.json'):
                        copy_new(source/f,out/f)
                    assert sha(out/'control.npz')==meta['control_sha256'] and sha(out/'complete.json')==meta['receipt_sha256']
                else:
                    copy_new(source/'inactive.json',out/'inactive.json')
            save(dest/'summary.json',dict(arm=name,description=protocol['roles'][name],cases=cases,
               active=sum(r['active'] for r in cases.values()),lock=sha(DEST/'lock.json')))
        copy_new(audit/'paired.csv',DEST/'paired.csv')
        save(DEST/'failures.json',dict(renderer=failed,inactive={k:[arm for arm,q in r['arms'].items() if not q['active']]
                                      for k,r in records.items() if not all(x['active'] for x in r['arms'].values())}))
        save(DEST/'summary.json',dict(completed=stamp(),lock=sha(DEST/'lock.json'),audit=tag,attempts=tags,
                 cases=records,failures=failed,table_sha256=sha(DEST/'paired.csv'),
                 arm_summaries={name:sha(DEST/name/'summary.json') for name in ARMS}))
    except Exception:
        save(audit/'failed.json',dict(utc=stamp(),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>=3
    publish(sys.argv[1],sys.argv[2:])
