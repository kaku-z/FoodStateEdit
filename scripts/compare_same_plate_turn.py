"""Paired endpoint diagnostics for three controls; no model output here."""
from trace_same_plate import *
from same_plate_readout import ImageDraw,ImageFont
from scipy.spatial.transform import Rotation


def analyze():
    out=D/'turn'
    out.mkdir()
    sheet=Image.new('RGB',(1422,1032),'#f6f6f1')
    d=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',22)
    for i,title in enumerate(['绑定时 f30','原控制 f64','调转角后 f64','屏幕误差与已知起伏']):
        d.text((32+348*i,28),title,font=font,fill='#154a41')
    rows=[]
    for i,(key,label) in enumerate(zip(PLAN,LABELS,strict=True)):
        src=D/key
        z=load(src/'scene/scene.npz')
        mesh=load(src/'scene/surface.npz')
        K=np.diag([5/3,5/3,1])@z['K']
        rec=read(src/'balanced/frontier.json')
        results=[]
        for mode in ('motion','balanced'):
            a=src/mode
            info=read(a/'complete.json')
            assert sha(a/'control.npz')==info['control_sha256']
            assert info['relative_volume_error']<1.e-8
            ref=load(a/'motion.npz')
            pose=ref['material_poses_camera']
            P=ref['poses_camera']
            A=np.linalg.solve(P[30:],pose[30:])
            assert np.abs(A-A[0]).max()<1.e-8
            control=load(a/'control.npz')
            rgb=np.bitwise_xor.accumulate(control['xor'],0)
            assert np.array_equal(rgb[0],z['photo'])
            for t in ([30,64] if mode=='motion' else [64]):
                L=control['labels'][t]
                h,whole=faces(mesh,pose[t],K,L)
                mask=L==1
                y,x=np.where(mask)
                y0,x0=np.where(whole)
                assert len(x)>0 and len(x0)>=len(x)
                p=int((x.min()+x.max()+1)//2)
                q=int((y.min()+y.max()+1)//2)
                w,b=188,145
                left=int(np.clip(p-w//2,0,640-w))
                top=int(np.clip(q-b//2,0,480-b))
                xy=(32+len(results)*348,87+315*i)
                patch=rgb[t,top:top+b,left:left+w]
                sheet.paste(Image.fromarray(patch).resize((328,253),Image.Resampling.LANCZOS),xy)
                a1=float(Rotation.from_matrix(pose[t,:3,:3]@np.linalg.inv(pose[30,:3,:3])).magnitude()*180/np.pi)
                width,height=int(np.ptp(x))+1,int(np.ptp(y))+1
                results.append(dict(mode=mode,t=t,visible_bbox=[width,height],whole_bbox=[int(np.ptp(x0))+1,int(np.ptp(y0))+1],
                    front_pixels=int(h.sum()),extrapolated=int((mask&~h).sum()),rotation=a1))
                d.text((xy[0],xy[1]+257),f'{label}　{width} × {height} px　{a1:.1f}°',font=font,fill='#203833')
        box=(1078,135+i*315)
        d.multiline_text(box,f"射线分离 D，像素\n{rec['old'][0]:.2f} → {rec['balanced'][0]:.2f}\n表面起伏 L，像素\n{rec['old'][1]:.2f} → {rec['balanced'][1]:.2f}\n转角补偿比例 {rec['eta']:.1%}",font=font,fill='#194b44',spacing=11)
        rows.append(dict(key=key,angle_fraction=rec['eta'],before=rec['old'],after=rec['balanced'],projections=results))
        print(key,[(a['visible_bbox'],a['whole_bbox'],a['extrapolated']) for a in results])
    save(out/'projection.json',rows)
    with (out/'compare.jpg').open('xb') as fp:sheet.save(fp,'JPEG',quality=97,subsampling=0)


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    analyze()
