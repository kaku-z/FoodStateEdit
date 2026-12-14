"""Measure pickup time on pre-existing development footage, in image units."""
from prepare_projected_pickup import OUT,Path,read,save,sha,np,cv2
R=Path('outputs/event_primitives_real20_20261205')
Q=OUT/'clock'
FRACTIONS=np.arange(-2,10)*.08


def panels():
    Q.mkdir(exist_ok=True)
    assert not any(Q.iterdir())
    rows=[]
    for r in read(R/'used_sources.json'):
        key=r['case_id']
        arr=np.load(R/'real_exports'/key/'event_primitives.npz')
        path=R/'source'/(key.split('_')[1]+'.mp4')
        assert sha(path)==r['video_source_sha256']
        cap=cv2.VideoCapture(str(path))
        rate=cap.get(cv2.CAP_PROP_FPS)
        assert abs(rate-float(arr['fps']))<1e-3
        x0,y0,x1,y1=np.rint(np.array(r['crop'])*([cap.get(3),cap.get(4)]*2)).astype(int)
        H,W=arr['image_hw']
        assert H==y1-y0 and W==x1-x0,(key,H,W,(x0,y0,x1,y1))
        y,x=np.nonzero(arr['source_cavity_mask'])
        start=r['source_frames'][0]+arr['event_frames'][2]
        times=start+np.rint(rate*FRACTIONS).astype(int)
        assert times.min()>=0 and times.max()<=r['source_frames'][1]
        rad=np.sqrt(len(y)/np.pi)
        center=np.array([x.mean()+x0,y.mean()+y0])
        scale=16/rad
        matrix=np.c_[scale*np.eye(2),[70,76]-center*scale]
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(times.min()))
        images=[]
        obs=[]
        for ix in range(times.min(),times.max()+1):
            if ix not in times:
                assert cap.grab()
                continue
            ok,im=cap.read()
            assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==ix+1
            patch=cv2.warpAffine(im,matrix,(140,140),flags=cv2.INTER_LINEAR)
            obs.append(patch.copy())
            cv2.circle(patch,(70,76),16,(128,110,65),1,cv2.LINE_AA)
            cv2.putText(patch,str(ix-start),(4,14),0,.4,(30,240,255),1,cv2.LINE_AA)
            cv2.line(patch,(0,75),(4,75),(40,210,245),1)
            cv2.line(patch,(70,136),(70,139),(40,210,245),1)
            images.append(patch)
        cap.release()
        assert len(images)==len(FRACTIONS)
        assert cv2.imwrite(str(Q/(key+'.png')),np.hstack(images))
        np.save(Q/(key+'.npy'),np.stack(obs))
        rows.append(dict(key=key,sha256=r['video_source_sha256'],source=r['source'],fps=rate,attach=int(start),
                         frames=times.tolist(),offsets=(times-start).tolist(),
                         source_center=center.tolist(),source_radius=rad,scale=scale))
        print(key,round(rad,1),start,flush=True)
    save(Q/'windows.json',rows)


if __name__=='__main__':
    assert __debug__
    panels()
