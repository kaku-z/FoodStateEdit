"""Inspect the meaningful frames of the lift. Only the contact sheets crop the raw videos."""
from intervention_cases import DEST,read,Image,ImageDraw,open_media,sha,crop,label,np,cv2,sys

TICKS=[28,30,32,33,35,38,46,64]


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in ('timing','transfer')
    cv2.setNumThreads(1)
    d=DEST/sys.argv[1]
    for r in read(d/'data.json'):
        tracks=r['clips']
        out=d/r['key']/'start.jpg'
        assert not out.exists()
        canvas=Image.new('RGB',(1660,80+144*len(tracks)),'#f5f6f1')
        ink=ImageDraw.Draw(canvas)
        label(ink,15,15,r['title']+'    /    LTX-2.5 · f28 姿态固定后    /    同一张照片、提示、种子    /    前六列使用固定取景框',19)
        for j,c in enumerate(tracks):
            name=r['labels'][j]
            assert len(name)<=10
            label(ink,12,132+j*144,name,15)
            v=d/c['clip']
            assert sha(v)==c['receipt']['raw_sha256']
            cap=open_media(v)
            for t in range(65):
                ok,x=cap.read()
                assert ok and x.shape==(576,768,3)
                if t in TICKS:
                    left=175+TICKS.index(t)*185
                    if not j:
                        label(ink,left,49,f'f{t}',16)
                    roi=np.array(r['box'][28 if t<=38 else t])
                    canvas.paste(crop(x[...,::-1],roi,180),(left,75+144*j))
            assert not cap.read()[0]
            cap.release()
        canvas.save(out,quality=97,subsampling=0)
        print(r['key'],r['labels'])
