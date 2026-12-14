"""Input check for matched broccoli clicks. All video sampling code stays unchanged."""
from freeze_same_plate import *
from prepare_transfer_ltx import scale,rgb_layout
from PIL import ImageDraw,ImageFont
from pathlib import Path

LABELS=['左下','上方','右下']
PRIOR=OUT/'ltx_transfer_input'
STAGE=OUT/'ltx_switch_input'


def prepare():
    lock=read(D/'protocol.json')
    assert sha(OUT/'switch_inputs/clicks.json')==lock['clicks']
    assert lock['prompt']==PROMPT and lock['observer']==sha(ROOT/'scripts/observe_click_scene.py')
    assert lock['selector']==sha(ROOT/'scripts/sam_pair.py')
    assert (ROOT/'scripts/run_followup_layouts.py').read_text('utf8').split('def main():')[1]==(ROOT/'scripts/run_switch_ltx.py').read_text('utf8').split('def main():')[1]
    STAGE.mkdir()
    copyfile(D/'protocol.json',STAGE/'switch.json')
    img=Image.new('RGB',(1548,1004),'#f4f5ef')
    d=ImageDraw.Draw(img)
    font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',24)
    d.text((36,20),'同一盘西兰花，改变点击位置',font=font,fill='#195953')
    for i,s in enumerate(['原图与正点','SAM3 选择的单件','三维控制 · 接触 f28','三维控制 · 离盘 f64']):
        d.text((36+i*377,72),s,font=font,fill='#213835')
    rows=[]
    bank=[]
    depth=[]
    for k,(key,xy) in enumerate(PLAN.items()):
        src=D/key
        b=src/'motion'
        v=read(b/'complete.json')
        assert v['tool']=='fork' and sha(b/'control.npz')==v['control_sha256']
        assert v['relative_volume_error']<1.e-8 and v['mean_delta_l1']>0
        z=load(b/'control.npz')
        clip=np.bitwise_xor.accumulate(z['xor'],axis=0)
        assert clip.shape==(65,480,640,3) and clip.dtype==np.uint8
        a=load(src/'scene/scene.npz')
        target=np.array(Image.open(src/'measurement/target.png'))>0
        assert np.array_equal(a['photo'],clip[0]) and np.array_equal(target,a['target'])
        assert np.array_equal(z['labels'][0]==1,target)
        assert target[xy[1],xy[0]] and target.sum()>150
        bank.append(target)
        depth.append(load(OUT/'switch_observation'/(key+'.npz'))['depth'])
        dest=STAGE/key
        dest.mkdir()
        copyfile(PRIOR/'broccoli_fork/first.png',dest/'first.png')
        rgb=np.stack([scale(f) for f in clip])
        assert np.array_equal(rgb[0],np.asarray(Image.open(dest/'first.png')))
        controls=rgb_layout(dest/'planned.mp4',rgb)
        rows.append(dict(key=key,xy=xy,prompt=PROMPT,condition_sha=v['control_sha256'],control=controls,
                         target=sha(src/'measurement/target.png'),first_sha256=sha(dest/'first.png'),
                         prior_image_only_protocol=sha(PRIOR/'protocol.json')))
        marked=clip[0].copy()
        cv2.circle(marked,tuple(xy),12,(0,50,48),4,cv2.LINE_AA)
        cv2.circle(marked,tuple(xy),9,(255,239,112),5,cv2.LINE_AA)
        selected=clip[0].copy()
        selected[target]=np.rint(.6*selected[target]+.4*np.array([23,235,206])).astype(np.uint8)
        cv2.drawContours(selected,cv2.findContours(target.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],-1,(34,255,214),3,cv2.LINE_AA)
        top=119+288*k
        for j,frame in enumerate([marked,selected,clip[28],clip[64]]):
            img.paste(Image.fromarray(frame).resize((356,267),Image.Resampling.LANCZOS),(36+377*j,top))
        d.rectangle((36,top,106,top+39),fill='#183e39')
        d.text((45,top+1),LABELS[k],font=font,fill='white')
        print(key,xy,int(target.sum()),float(v['mean_delta_l1']),flush=True)
    assert np.max(np.stack(bank).sum(0))==1
    assert len({r['first_sha256'] for r in rows})==1 and len({r['control']['rgb_sha256'] for r in rows})==3
    assert np.array_equal(depth[0],depth[1]) and np.array_equal(depth[0],depth[2])
    save(STAGE/'protocol.json',dict(seed=11,reference_dir=PRIOR.name,cases=rows,frozen=sha(D/'protocol.json')))
    with (D/'target_and_plan.jpg').open('xb') as fp:img.save(fp,'JPEG',quality=96,subsampling=0)
    with tarfile.open(OUT/'ltx_switch_input.tar','x') as z:z.add(STAGE,arcname=STAGE.name)
    print('same photograph, same depth, three disjoint targets',sha(OUT/'ltx_switch_input.tar'))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    cv2.setNumThreads(1)
    prepare()
