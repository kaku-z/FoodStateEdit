"""Fixed matched crops from raw clips. Geometry determines all frames and crops before decoding."""
from ray_sheets import row_data,clips,viewport,crop,NAMES,TYPE,INK,BG,ACCENT,SOFT,Image,ImageDraw,label,BASE,cv2,np
import sys


def panels(out):
    out.mkdir()
    rows=row_data('ray1')
    stamps=(0,24,30,36,44,50,56,64,64)
    for r in rows:
        masks=[np.load(r[a]/'control.npz')['labels'] for a in ('old','new')]
        boxes=[viewport(masks,j) for j in stamps[:-1]]+[viewport(masks,0)]
        canvas=Image.new('RGB',(1965,1048),BG)
        d=ImageDraw.Draw(canvas)
        label(d,18,10,NAMES[r['scene']]+' · '+TYPE[r['tool']]+'     /     上下两行为同一模型的原姿态与优化转向     /     原图指定位置见最右列',21,INK,True)
        for ix,j in enumerate(stamps):
            label(d,133+203*ix,50,'f64 · 原位置' if ix==8 else 'f'+str(j),16,SOFT)
        for j,(kind,title) in enumerate(zip(['geometry','video','vace'],['控制','LTX-2.5','VACE'],strict=True)):
            pair,_=clips(r,kind)
            for k,frames in enumerate(pair):
                y=80+j*323+k*154
                label(d,15,y+44,title,17,INK,True)
                label(d,15,y+73,('原姿态','优化转向')[k],16,(SOFT,ACCENT)[k])
                for ix,(frame,box) in enumerate(zip(stamps,boxes,strict=True)):
                    canvas.paste(crop(frames[frame],box,200),(133+203*ix,y))
            del pair,frames
        canvas.save(out/(r['key']+'.jpg'),quality=95,subsampling=0)
        print(r['key'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    panels(BASE/sys.argv[1])
