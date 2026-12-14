"""Compare three fixed source sites across the same-plate interventions. Includes all original decodes."""
from pack_same_plate import *
from build_balance import open_media,inspect_movie
from PIL import Image,ImageFont,ImageDraw
from shutil import copyfile
import subprocess

JOB=OUT/'ltx_switch'
M=D/'measure'
E=D/'show'
TIMES=(0,24,28,36,43,54,64)


def controls(k):
    src=D/k/'motion/control.npz'
    assert sha(src)==read(D/k/'motion/complete.json')['control_sha256']
    return load(src)


def regions():
    M.mkdir()
    assert sha(STAGE/'switch.json')==sha(D/'protocol.json')
    banks=[controls(k) for k in PLAN]
    labels=np.stack([b['labels'] for b in banks])
    assert labels.shape==(3,65,480,640)
    neutral=~(labels[:,55:]>0).any((0,1))
    record=[]
    for k,b in zip(PLAN,banks,strict=True):
        source=b['labels'][0]==1
        eroded=cv2.erode(source.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0
        m=eroded&neutral
        assert m.sum()>0 and not labels[:,55:,m].any()
        x=np.bitwise_xor.accumulate(b['xor'],0)
        Z=x[64].astype(float)-x[0]
        assert (Z[m]**2).sum()>0
        file=M/(k+'.npz')
        with file.open('xb') as stream:np.savez_compressed(stream,active=m,background=x[64],photo=x[0])
        record.append(dict(name=k,source=int(source.sum()),core=int(eroded.sum()),common=int(m.sum()),sha=sha(file)))
    save(M/'protocol.json',dict(utc=datetime.now(timezone.utc).isoformat(),inputs=sha(STAGE/'protocol.json'),regions=record,
         window=[55,64],denominator='For source j, inside its visible mask eroded by 3 px. Exclude every planned moving foreground across all three conditions in frames 55 to 64.',
         comparison='Per-frame signed projection of decoded change from own f0 onto (estimated vacated site j f64 minus input). Same scale and pixels per column. Mean across 10 frames. No threshold and no identity score.',
         warning='Model may move the plate. Unselected sites can be affected by reflected light or the fork. No plate ground truth.'))
    print(record)


def readout():
    lock=read(M/'protocol.json')
    assert lock['inputs']==sha(STAGE/'protocol.json')
    E.mkdir()
    region=[]
    for r in lock['regions']:
        p=M/(r['name']+'.npz')
        assert sha(p)==r['sha']
        q=load(p)
        region.append((q['active'],q['background'].astype(float)-q['photo']))
    settings=read(JOB/'settings.json')
    assert settings['project_hooks']==[] and settings['protocol_sha256']==lock['inputs']
    assert len(read(JOB/'finished.json'))==3
    data=[]
    clips=[]
    for i,(k,s) in enumerate(zip(PLAN,read(STAGE/'protocol.json')['cases'],strict=True)):
        assert k==s['key'] and s['xy']==PLAN[k] and s['prompt']==PROMPT
        d=JOB/'planned'/k/'11'
        u=read(d/'complete.json')
        assert u in read(JOB/'finished.json')
        assert u['prompt']==PROMPT and u['seed']==11
        assert sha(STAGE/k/'first.png')==s['first_sha256']==u['first_sha256']
        assert [sha(STAGE/k/'planned.mp4')]==u['layout_sha256']==[s['control']['sha256']]
        assert sha(d/'raw.mp4')==u['raw_sha256']
        dest=E/(k+'.mp4')
        copyfile(d/'raw.mp4',dest)
        assert sha(dest)==u['raw_sha256']
        inspect_movie(dest,768,576)
        cap=open_media(dest)
        rgb=np.empty((65,576,768,3),dtype='uint8')
        for f in range(65):
            ok,bgr=cap.read()
            assert ok and bgr.shape==rgb[f].shape
            rgb[f]=bgr[...,::-1]
        assert not cap.read()[0]
        cap.release()
        clips.append(rgb)
        seq=np.stack([cv2.resize(a,(640,480),interpolation=cv2.INTER_AREA) for a in rgb])
        cols=[]
        for m,direction in region:
            v=direction[m]
            delta=seq[:,m].astype(float)-seq[0,m]
            z=np.sum(delta*v[None],axis=(1,2))/np.sum(v*v)
            l1=np.abs(delta).mean((1,2))
            assert np.isfinite(z).all() and z[0]==0 and l1[55:].mean()>0
            cols.append(dict(n=len(v),projection=z.tolist(),rgb_l1=l1.tolist(),late=float(z[55:].mean()),late_l1=float(l1[55:].mean())))
        data.append(dict(key=k,receipt=u,xy=PLAN[k],sites=cols))
        print(k,[round(z['late'],4) for z in cols],[round(z['late_l1'],2) for z in cols],flush=True)
    assert len({z['receipt']['raw_sha256'] for z in data})==3
    assert len({z['receipt']['first_sha256'] for z in data})==1
    save(E/'result.json',dict(rows=data,measure=lock,code=sha(Path(__file__))))
    contact(clips)
    copyfile(D/'target_and_plan.jpg',E/'plan.jpg')


def contact(clips):
    font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',25)
    bg='#f4f5ef'
    w,h=356,267
    sheet=Image.new('RGB',(1548,934),bg)
    d=ImageDraw.Draw(sheet)
    for j,name in enumerate(['输入与点选','叉头靠近 · f24','取走中 · f43','模型输出 · f64']):
        d.text((36+j*377,22),name,font=font,fill='#124c47')
    banner=Image.new('RGB',(3*576,66),bg)
    for i,k in enumerate(PLAN):
        draw=ImageDraw.Draw(banner)
        draw.text((22+i*576,15),'点击'+LABELS[i]+' · LTX-2.5',fill='#133633',font=font)
        pos=PLAN[k]
        for j,f in enumerate([0,24,43,64]):
            if j==0:
                a=Image.open(OUT/'switch_inputs'/(k+'.png'))
                draw=ImageDraw.Draw(a)
                x,y=pos
                draw.ellipse((x-12,y-12,x+12,y+12),outline='#142324',width=5)
                draw.ellipse((x-10,y-10,x+10,y+10),outline='#ffeb67',width=5)
            else:
                a=Image.fromarray(clips[i][f])
            sheet.paste(a.resize((w,h),Image.Resampling.LANCZOS),(36+377*j,70+i*284))
    with (E/'before_after.jpg').open('xb') as fp:sheet.save(fp,'JPEG',quality=96,subsampling=0)
    frames=np.stack([np.vstack([np.asarray(banner),np.hstack([cv2.resize(arm[t],(576,432),interpolation=cv2.INTER_AREA) for arm in clips])]) for t in range(65)])
    assert frames.shape==(65,498,1728,3)
    path=E/'compare.mp4'
    subprocess.run(['ffmpeg','-loglevel','error','-n','-nostdin','-f','rawvideo','-video_size','1728x498','-pixel_format','rgb24','-framerate','24','-i','pipe:0','-an','-threads','3','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],input=frames.tobytes(),check=True)
    cap=open_media(path)
    assert int(cap.get(7))==65 and cap.get(5)==24.
    cap.release()


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    {'regions':regions,'readout':readout}[sys.argv[1]]()
