"""Two additional, already used development photos. Fixed click and three utensils."""
from prepare_transfer_ltx import task,NOUN,ACTION,BASE,OUT,read,save,sha,sha256,np,cv2,Image,sys,scale,rgb_layout
from ray_batch import run,ROOT
from pathlib import Path
import shutil
X=BASE/'dev_extra'
G=X/'grid'
D=OUT/'ltx_extended_input'
NOUN.update(s07='piece of stewed beef',s08='piece of fried chicken')


def inputs():
    D.mkdir()
    data=read(G/'protocol.json')
    attempts=data['attempts']
    assert {r['id'] for r in attempts}=={n+'_'+a for n in ('s07','s08') for a in ACTION} and len(attempts)==6
    tasks=[]
    for r in attempts:
        name=r['sample']
        src=X/'inputs'/name
        photo=np.asarray(Image.open(OUT/'extra_inputs'/(name+'.png')))
        scene=np.load(src/'scene.npz')
        assert np.array_equal(photo,scene['photo']) and scene['target'].shape==(480,640)
        q=dict(name=name,tool=r['tool'])
        p=D/r['id']
        p.mkdir()
        Image.fromarray(scale(photo)).save(p/'first.png')
        tasks.append(dict(r,prompt=task(q,scene['target']),first_sha256=sha(p/'first.png'),
                          photo_sha256=sha256(photo.tobytes()).hexdigest(),scene_sha256=sha(src/'scene.npz')))
    save(D/'requests.json',dict(requests=tasks,arms=['image_only','planned'],width=768,height=576,frames=65,
          fps=24,seed=11,grid_sha=sha(G/'protocol.json'),clicks_sha=sha(OUT/'extra_inputs/clicks.json')))
    print('requests',len(tasks),sha(D/'requests.json'))


def compatible():
    response=read(G/'attempts.json')
    spec=read(D/'requests.json')
    assert sha(G/'protocol.json')==spec['grid_sha'] and response['n']>0
    for trial,task0 in zip(response['rows'],spec['requests'],strict=True):
        key=trial['id']
        assert key==task0['id'] and sha(G/(key+'.log'))==trial['log_sha']
        assert sha(X/'inputs'/trial['sample']/'scene.npz')==task0['scene_sha256']
        assert (trial['status']=='control')==(trial['exit_code']==0)==((G/key/'complete.json').is_file())
    return response,spec

def arm():
    response,spec=compatible()
    cases=[]
    for row,trial in zip(spec['requests'],response['rows'],strict=True):
        key=row['id']
        dest=D/key
        cell=dict(key=key,prompt=row['prompt'],first_sha256=row['first_sha256'],exit_code=trial['exit_code'])
        if trial['exit_code']==0:
            archive=G/key/'control.npz'
            meta=read(G/key/'complete.json')
            assert sha(archive)==meta['control_sha256']
            rgb=np.bitwise_xor.accumulate(np.load(archive)['xor'],axis=0)
            clip=np.stack([scale(f) for f in rgb])
            image=np.asarray(Image.open(dest/'first.png'))
            diff=float(abs(clip[1:].astype(np.int16)-image).mean())
            assert diff>0 and np.array_equal(clip[0],image)
            cell.update(archive=sha(archive),delta_l1=diff,control=rgb_layout(dest/'planned.mp4',clip))
        else:
            assert key in response['failed']
            cell.update(failure_log_sha=trial['log_sha'])
        cases.append(cell)
        print(key,trial['exit_code'],flush=True)
    shutil.copyfile(G/'attempts.json',D/'attempts.json')
    save(D/'protocol.json',dict(cases=cases,paired=response['n'],request_sha256=sha(D/'requests.json'),
          attempts_sha256=sha(D/'attempts.json')))


def lift():
    response,spec=compatible()
    out=X/'ray1'
    out.mkdir()
    items=[dict(key=r['id'],src=str(X/'inputs'/r['sample']),base=str(G/r['id']))
           for r in response['rows'] if r['exit_code']==0]
    run(out,'plan',items,[ROOT/'scripts'/(n+'.py') for n in ['solve_ray_motion','ray_lift','com_margin']],threads=1)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    dict(freeze=inputs,controls=arm,lift=lift)[sys.argv[1]]()
