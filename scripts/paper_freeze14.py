"""Development-only experiments. Freeze comparison units and primary readouts before new decodes."""
from datetime import datetime,timezone
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/pickup_paper_20261214'
R=ROOT/'outputs/pickup_contact_20261213'
T=ROOT/'outputs/pickup_transfer_20261213'
SITES={"potato":[[444,363],[421,323],[505,339]],"broccoli":[[338,308],[459,164],[423,296]],"pineapple":[[431,167],[449,104],[496,166]],"roast":[[525,372],[383,275],[494,139]],"chicken":[[244,269],[358,240],[315,104]],"sausage":[[406,82],[341,46],[363,119]]}
CHOICE=['lower_left','upper','lower_right']
SEEDS=[11,23,47]
ACTIONS='potato_fork broccoli_fork pineapple_fork roast_fork chicken_fork sausage_fork broccoli_chopsticks pineapple_chopsticks potato_spoon pineapple_spoon'.split()
LINE='A steady close-up of a meal. From the right, a stainless steel fork enters the frame, pierces a single broccoli floret and lifts it clear of the plate. The same piece stays on the utensil and the space it occupied becomes visible. The camera remains still.'
LOC=['the lower left broccoli floret','the upper broccoli floret','the lower right broccoli floret']
def read(p):
    return json.loads(p.read_text('utf8'))
def sha(p):
    assert p.is_file(),p
    return sha256(p.read_bytes()).hexdigest()
def save(p,x):
    with p.open('x',encoding='utf8') as f:
        json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def design():
    assert __debug__ and not (P/'lock.json').exists()
    inputs=['ltx_switch','ltx_transfer','ltx_carry','vace_carry']
    declarations={n:sha(R/(n+'_input/protocol.json')) for n in inputs}
    old={n:read(R/n/'finished.json') for n in inputs}
    switch=read(R/'ltx_switch_input/protocol.json')['cases']
    cases=read(R/'ltx_carry_input/protocol.json')['cases']
    vaces=read(R/'vace_carry_input/protocol.json')['pairs']
    assert [q['key'] for q in cases]==[q['key'] for q in vaces]==ACTIONS
    assert [q['key'] for q in switch]==CHOICE
    table=[];archive=[]
    def task(model,part,arm,key,seed,prompt,source,group,control,prior=''):
        assert model in ('ltx','vace') and seed in SEEDS
        q=dict(model=model,group=group,part=part,arm=arm,key=key,seed=seed,prompt=prompt,photo_path=source,control=control,prior=prior)
        table.append(q)
        if prior:
            job,orig=prior.split('/')
            r,=[x for x in old[job] if x['arm']==orig and x['case']==key]
            p=R/prior/key/'11/raw.mp4'
            assert r['seed']==seed==11 and r['frames']==65 and r['fps']==24 and r['prompt']==prompt
            assert r['raw_sha256']==sha(p)
            if model=='ltx':
                assert r['first_sha256']==sha(R/source/'first.png')
                assert r['layout_sha256']==([sha(R/source/'planned.mp4')] if control else [])
            else:
                assert r['control_sha256']==sha(T/'coupled1'/key/'control.npz')
            archive.append(dict(file=p.relative_to(ROOT).as_posix(),sha=r['raw_sha256'],run=job))
    for model,seeds in [('ltx',SEEDS),('vace',[11])]:
        for seed in seeds:
            task(model,'choice','neutral','unassigned',seed,LINE,'ltx_switch_input/lower_left',model+'_select','')
            for n,e in enumerate(switch):
                k=e['key']
                assert e['prompt']==LINE and e['condition_sha']==sha(T/'three_clicks'/k/'motion/control.npz')
                direct=LINE.replace('a single broccoli floret',LOC[n])
                assert direct!=LINE
                for arm,prompt,clip in [('locate',direct,''),('locate3d',direct,'motion'),('click',LINE,'motion'),('turn',LINE,'balanced')]:
                    prior='ltx_switch/planned' if model=='ltx' and arm=='click' and seed==11 else ''
                    group=model+('_turn' if arm=='turn' else '_select')
                    task(model,'choice',arm,k,seed,prompt,'ltx_switch_input/'+k,group,clip,prior)
    for model,seeds in [('ltx',SEEDS),('vace',[11,23])]:
        for seed in seeds:
            for c,v in zip(cases,vaces,strict=True):
                k=c['key'];z=T/'coupled1'/k/'control.npz'
                labels=np.load(z,allow_pickle=False)['labels']
                x,y=SITES[k.split('_')[0]][0]
                assert labels.shape==(65,480,640) and labels[0,y,x]==1
                assert c['prompt']==v['prompt'] and sha(z)==c['condition_sha']==v['carry']
                for arm in ['image','full','flat']:
                    prior=''
                    if seed==11 and arm=='full':
                        prior=dict(ltx='ltx_carry/planned',vace='vace_carry/carry')[model]
                    if model=='ltx' and seed==11 and arm=='image':
                        prior='ltx_transfer/image_only'
                    group=model+('_flat' if arm=='flat' else '_seed'+str(seed))
                    task(model,'paired',arm,k,seed,c['prompt'],'ltx_carry_input/'+k,group,'' if arm=='image' else arm,prior)
                if seed==11:
                    for arm in (['a0t0','a1t0','a0t1','no_ambient','keep_photo'] if model=='ltx' else ['a0t0']):
                        task(model,'paired',arm,k,seed,c['prompt'],'ltx_carry_input/'+k,model+'_'+arm,arm)
    assert len(archive)==33 and len(table)==262
    assert len({(r['part'],r['model'],r['arm'],r['key'],r['seed']) for r in table})==len(table)
    groups={g:sum(t['group']==g and not t['prior'] for t in table) for g in sorted({t['group'] for t in table})}
    assert sum(groups.values())==229
    probes={'photo_names':list(SITES),'sites':SITES,'radii_px':[6,10,14],'primary_radius':10,
        'grid':'640x480. Disk around each integer coordinate, inclusive. Resize RGB via OpenCV INTER_AREA. First center is main target. For broccoli choice use 0/1/2 in order.',
        'late':[55,64],'baseline':'decoded f0 of each movie','negative_window':[1,10],
        'changed':'d[j] = late mean over frames,pixels,channels of abs(Y_t-Y_0) in 8-bit RGB. Larger need not mean removal.',
        'score':'target d minus mean other d. Include all occlusions, no post-hoc motion exclusions. Also count d_target strictly greater than both others. Descriptive, not an identity or naturalness score.',
        'promptControl':'Same location words for locate vs locate3d. Neutral has one real output per seed and model. Never count three assignments for it. Same input as click except layout.',
        'track':'CoTracker3 offline on raw decoded clips, f0 queries 9 points on each disk (all combinations dx,dy in {-5,0,5}). Main motion contrast is mean of distance from starting position times visibility over all 90 observations per disk less mean distractors. Also report visibility, visible-only distance and camera motion sensitivity from fixed grid anchors. No setting-specific tracks as input. No tracking result interpreted as identity.',
        'appearance':'J from matched projected source pairs for geometry comparisons, with common vs visibility contribution. No self-projection-based J for uncontrolled videos. Diagnostic only.',
        'units':'Descriptive paired development. Mean across seeds per action then actions per photo then equal weights across 6 photos. Also report action-level. Photo-cluster 95% resampling intervals for differences, enumerate all 6^6 size-six samples with replacement. No claim of significance. No intervals across frames, seeds or the single switch photo.',
        'qualification':'Separate the 10 preselected feasible recipes from 6x3 click-only planning requests and all failure records. Freeze original raw files and local measurement sites now. Already seen development images, no untouched test, no human or automated identity success labels.',
        'comparisons':['paired/full minus image and full minus flat, by backend. Image keeps sampler, stills, prompt and seed but no dynamic clip, VACE neutral later input.','choice/locate3d minus locate. click vs one neutral context. turn vs click changes multiple things and is exploratory.','ablation seed 11 A wrist correction and T shared schedule, old and new. full equals a1t1. A effect half the sum of simple differences. T likewise. Interaction full-a1t0-a0t1+a0t0. VACE a0t0 vs full.','source layer removal no_ambient vs full. keep_photo is an explicit failure control to estimate sensitivity, not a competing model.'],
        'coverage':'For newly built intermediate arms, no substituting outputs. Record any absent inputs, report paired counts and effects only on matched inputs. Equal seeds within comparison.'}
    data=dict(created_utc=datetime.now(timezone.utc).isoformat(),version='p14.1',script=sha(Path(__file__)),placement=sha(P/'anchor_placement.jpg'),
              protocol_hashes=declarations,descriptive_only=True,measure=probes,positions=CHOICE,actions=ACTIONS,groups=groups,archive=archive,table=table)
    save(P/'lock.json',data)
    lock=sha(P/'lock.json')
    with (P/'lock.sha256').open('x') as f: f.write(lock+'  lock.json\n')
    print(lock,len(table),len(archive),groups)
if __name__=='__main__':
    design()
