"""Combine original videos for viewing. Input frames stay at native scale."""
from carry_media import HUB,SELECT,SAMPLES,LABELS,read,sha,NAMES,TYPE,Image,ImageDraw,crop,label,open_media,sys,cv2,np,subprocess


def compare(mode):
    assert mode in LABELS
    rows=read(HUB/'control/data.json')
    records=read(HUB/mode/'data.json')
    assert [r['key'] for r in rows]==[v['key'] for v in records]==SELECT
    dest=HUB/(mode+'.mp4')
    assert not dest.exists()
    w,h=(768,576) if mode=='ltx' else (640,480)
    W,H=2*w+268,h+152
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pixel_format','rgb24',
        '-video_size',f'{W}x{H}','-framerate','24','-i','pipe:0','-an','-c:v','libx264','-threads','2',
        '-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    for i,(r,s) in enumerate(zip(rows,records,strict=True)):
        k=r['key']
        folder=HUB/mode/k
        name,tool=k.split('_')
        title=NAMES[name]+'  ·  '+TYPE[tool]
        card=Image.new('RGB',(W,H),'#f6f6ef')
        d=ImageDraw.Draw(card)
        d.rectangle((0,0,W,46),'#122d34')
        label(d,20,12,'FOODSTATEEDIT    /    夹稳以后，抬起的是原来的这一块吗？',19,'white',True)
        label(d,W-388,13,LABELS[mode]+'    ·    开发照片    ·    65 帧 / 24 fps',16,'#b0f1dc')
        label(d,22,68,'原图局部',18)
        for x,t,col in [(238,'原方案','#16363a'),(w+252,'联合方案','#007454')]:
            label(d,x,62,t,26,col,True)
        card.paste(Image.open(HUB/'control'/k/'target.png').resize((200,150),Image.Resampling.LANCZOS),(18,100))
        label(d,18,284,NAMES[name],26,'#16363a',True)
        label(d,19,332,TYPE[tool],21)
        label(d,19,412,'看餐具接触处',17)
        label(d,19,445,'再看原来的位置',17)
        label(d,19,H-36,f'{i+1:02}  /  {len(SELECT):02}',17)
        foot='同一张照片和同一目标。两段控制仅用于查看生成前的差异。' if mode=='control' else '同一首帧、文字、采样设置及种子 11。左右均为模型原片，播放顺序一致。'
        label(d,238,H-36,foot,16)
        sheet=Image.new('RGB',(1810,394),'#f6f6ef')
        t=ImageDraw.Draw(sheet)
        label(t,13,13,title+'    /    '+LABELS[mode]+'    /    左侧八列跟随计划位置。最右列固定在原来放食物的位置。',19)
        for q,name in enumerate(('原方案','联合方案')):
            label(t,9,136+q*151,name,18)
        for j,f in enumerate(SAMPLES):
            label(t,98+190*j,54,f'f{f}',18)
        label(t,1618,54,'f64 原位',18)
        ds=[]
        for j in range(2):
            src=folder/(str(j)+'.mp4')
            assert sha(src)==(r['display_sha'][j] if mode=='control' else s['files'][j]['raw_sha256'])
            decoder=open_media(src)
            assert decoder.get(5)==24.
            ds.append(decoder)
        frame=np.array(card)
        for f in range(65):
            for j,a in enumerate(ds):
                ok,img=a.read()
                assert ok and img.shape==(h,w,3)
                x=238+(w+14)*j
                frame[100:100+h,x:x+w]=img[...,::-1]
                if f in SAMPLES:
                    sheet.paste(crop(img[...,::-1],np.asarray(r['box'][f]),184),(98+190*SAMPLES.index(f),86+151*j))
                    if f==64:
                        sheet.paste(crop(img[...,::-1],np.asarray(r['box'][0]),184),(1618,86+151*j))
            frame[-5:,:round(W*(f+1)/65)]=[0,128,95]
            p.stdin.write(frame.tobytes())
        for cap in ds:
            assert not cap.read()[0]
            cap.release()
        with (folder/'strip.jpg').open('xb') as fh:
            sheet.save(fh,'JPEG',quality=96,subsampling=0)
        print(k,flush=True)
    p.stdin.close()
    assert p.wait()==0
    cap=open_media(dest)
    assert cap.get(5)==24.
    for _ in range(len(rows)*65):
        ok,img=cap.read()
        assert ok and img.shape==(H,W,3)
    assert not cap.read()[0]
    cap.release()
    print(sha(dest),dest,flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    compare(sys.argv[1])
