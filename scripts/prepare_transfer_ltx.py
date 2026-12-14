"""Lock a common prompt and input for all requests, including refused actions."""
from prepare_pickup_ltx import OUT,read,save,sha,sha256,np,cv2,Image,sys,rgb_layout,scale
from benchmark_pickups import BASE,TOOLS
import shutil

NOUN=dict(potato='roasted potato wedge',broccoli='broccoli floret',pineapple='pineapple chunk',
          roast='roasted potato piece',sausage='sausage piece',chicken='glazed chicken piece')
ACTION=dict(fork=('a stainless steel fork','pierces'),spoon=('a stainless steel spoon','slides under'),
            chopsticks=('a pair of wooden chopsticks','pinches'))


def task(q,mask):
    # Same verbal cue for the two conditions. No mask, arrows or boxes drawn on the photo.
    y,x=np.argwhere(mask).mean(0)/np.array(mask.shape)
    where=('top','middle','bottom')[int(3*y)]+' '+('left','center','right')[int(3*x)]
    subject,verb=ACTION[q['tool']]
    return (f'A steady close-up of a meal. From the right, {subject} enters the frame, {verb} '
            f'the single {NOUN[q["name"]]} in the {where} of the frame and lifts it clear of the plate. '
            'The same piece stays on the utensil and the space it occupied becomes visible. '
            'The camera remains still.')


def freeze(grid,dest):
    dest.mkdir()
    data=read(grid/'protocol.json')
    fields=[]
    for row in data['attempts']:
        d=BASE/row['group']/'inputs'/row['name']
        key=row['id']
        x=np.load(d/'scene.npz')
        assert sha(d/'scene.npz')==data['hashes'][(d/'scene.npz').relative_to(BASE.parents[1]).as_posix()]
        fields.append(dict(row,prompt=task(row,x['target']),photo_sha=sha256(x['photo'].tobytes()).hexdigest()))
    assert len(fields)==18
    save(dest/'requests.json',dict(requests=fields,arms=['image_only','planned'],
        stage='all 18 image_only; planned only for cells with valid rendered conditions; failure kept in denominator',
        driver='same LTX-2.5 22B distilled + Layout IC-LoRA in both arms, with no reference video vs planned RGB video',
        seed=11,width=768,height=576,frames=65,fps=24,grid_sha=sha(grid/'protocol.json')))


def prepare(grid,dest):
    requests=read(dest/'requests.json')
    rows=read(grid/'all_attempts.json')['rows']
    assert sha(grid/'protocol.json')==requests['grid_sha']
    cases=[]
    for q,receipt in zip(requests['requests'],rows,strict=True):
        key=q['id']
        assert key==receipt['id']
        d=dest/key
        d.mkdir()
        x=np.load(BASE/q['group']/'inputs'/q['name']/'scene.npz')
        photo=x['photo']
        assert sha256(photo.tobytes()).hexdigest()==q['photo_sha']
        first=scale(photo)
        Image.fromarray(first).save(d/'first.png')
        entry=dict(key=key,prompt=q['prompt'],first_sha256=sha(d/'first.png'),exit_code=receipt['exit_code'])
        if receipt['exit_code']==0:
            info=read(grid/key/'complete.json')
            mp=grid/key/'control.npz'
            assert sha(mp)==info['control_sha256'] and info['tool']==q['tool']
            v=np.load(mp)
            raw=np.bitwise_xor.accumulate(v['xor'],axis=0)
            assert raw.shape==(65,480,640,3) and np.array_equal(raw[0],photo)
            f=np.stack([scale(im) for im in raw])
            diff=float(abs(f[1:].astype(np.int16)-first).mean())
            assert np.array_equal(f[0],first) and diff>0.
            entry.update(archive=sha(mp),delta_l1=diff,control=rgb_layout(d/'planned.mp4',f))
        else:
            assert key in read(grid/'all_attempts.json')['failed']
            assert not (grid/key/'complete.json').exists()
            entry.update(failure_log_sha=sha(grid/(key+'.log')))
        print(key,entry['exit_code'],flush=True)
        cases.append(entry)
    save(dest/'protocol.json',dict(cases=cases,request_sha256=sha(dest/'requests.json'),
         attempts_sha256=sha(grid/'all_attempts.json'),paired=sum(q['exit_code']==0 for q in cases)))
    shutil.copyfile(grid/'all_attempts.json',dest/'attempts.json')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cmd,grid,folder=sys.argv[1:]
    cv2.setNumThreads(2)
    dict(freeze=freeze,prepare=prepare)[cmd](BASE/grid,OUT/folder)
