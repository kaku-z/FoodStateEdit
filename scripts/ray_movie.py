"""Side by side model clips with captions outside their original frames, for viewing only."""
from build_transfer_gallery import BASE,OUT,read,sha,NAMES,TYPE,np,cv2,subprocess,sys
from ray_sheets import pair_files,row_data,label,crop,viewport,Image,ImageDraw

def film(dest,mode):
    assert not dest.exists() and mode in ['ltx','vace']
    rows=row_data('ray1')
    w,h=(768,576) if mode=='ltx' else (640,480)
    H,W=h+156,2*w+270
    process=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pixel_format','rgb24',
         '-video_size',f'{W}x{H}','-framerate','24','-i','pipe:0','-c:v','libx264','-an','-crf','15','-threads','3',
         '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    for i,row in enumerate(rows):
        key=row['key']
        card=Image.new('RGB',(W,H),'#f6f7f3')
        draw=ImageDraw.Draw(card)
        draw.rectangle([0,0,W,44],'#122f32')
        label(draw,24,10,'FOODSTATEEDIT    /    同一口食物，怎样抬起来更容易认出？',18,'#d4f5e5',True)
        model='LTX-2.5' if mode=='ltx' else 'Wan2.1 VACE 1.3B'
        label(draw,W-412,12,model+'    ·    开发照片    ·    seed 11',17,'white')
        label(draw,23,70,'原图局部',20)
        label(draw,240,63,'原轨迹',26,'#122f32',True)
        label(draw,252+w,63,'优化转向',26,'#007358',True)
        label(draw,442+w,68,'补偿角 %.1f°   /   保持接触和质心路径'%row['theta'],19)
        ctl=[np.load(row[u]/'control.npz') for u in ('old','new')]
        rect=viewport([x['labels'] for x in ctl],0)
        card.paste(crop(ctl[0]['xor'][0],rect,200),(18,105))
        label(draw,22,290,NAMES[row['scene']],25,'#122f32',True)
        label(draw,22,334,TYPE[row['tool']],21)
        label(draw,22,416,'末帧原面占比',18)
        fr=[row[a+'_flux']['frames'][-1]['photo']*100 for a in ('old','new')]
        label(draw,22,452,'%.1f%% → %.1f%%'%tuple(fr),20,'#007358',True)
        label(draw,22,489,'按三维控制计算',16)
        label(draw,20,H-36,'%02d / %02d    ·    24 fps'%(i+1,len(rows)),16)
        label(draw,240,H-36,'同一首帧、提示词和采样设置。两段成片均保留原始解码内容，仅并排展示。',16)
        files=pair_files(key) if mode=='ltx' else [OUT/'vace_ray'/v/key/'11/raw.mp4' for v in ('old','ray')]
        caps=[]
        for path in files:
            assert sha(path)==read(path.with_name('complete.json'))['raw_sha256']
            c=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            assert c.isOpened() and c.get(5)==24.
            caps.append(c)
        for frame in range(65):
            out=np.array(card)
            for pos,c in enumerate(caps):
                ok,v=c.read()
                assert ok and v.shape==(h,w,3)
                x=240+pos*(w+12)
                out[105:105+h,x:x+w]=v[...,::-1]
            out[-5:,:round(W*(frame+1)/65)]=[0,134,98]
            process.stdin.write(out.tobytes())
        for c in caps:
            assert not c.read()[0]
            c.release()
        print(key,flush=True)
    process.stdin.close()
    assert process.wait()==0
    c=cv2.VideoCapture(str(dest))
    assert c.get(5)==24.
    for _ in range(len(rows)*65):
        ok,img=c.read()
        assert ok and img.shape==(H,W,3)
    assert not c.read()[0]
    c.release()
    print(len(rows)*65,sha(dest),flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    film(BASE/('paired_motion_'+sys.argv[1]+'.mp4'),sys.argv[1])
