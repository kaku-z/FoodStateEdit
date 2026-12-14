"""Make presentation-only crops of matched conditions, using one crop per frame across arms."""
from paper_contour14 import *
from PIL import Image,ImageFont,ImageDraw
import os

SHOW=['roast_fork','potato_spoon','broccoli_chopsticks']
NAME=['Roasted potato  /  Fork','Potato wedge  /  Spoon','Broccoli  /  Chopsticks']

def bbox(a,b):
    # Fixed scale throughout an action. Centre the same window on the union of projected loads.
    limits=[]
    for u,v in zip(a,b,strict=True):
        y,x=np.nonzero((u==1)|(v==1))
        limits.append([int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
    x0,y0,x1,y1=np.array(limits).T
    w=max(192,16*int(np.ceil(max(max(x1-x0)+48,4/3*(max(y1-y0)+48))/16)))
    h=w*3//4
    assert 0<w<=640 and 0<h<=480 and len(limits)==65
    x=np.clip((x0+x1-w)//2,0,640-w)
    y=np.clip((y0+y1-h)//2,0,480-h)
    assert (x<=x0).all() and (x+w>=x1).all() and (y<=y0).all() and (y+h>=y1).all()
    return np.array([x,y,x+w,y+h]).T.tolist()

def paper(tag,models):
    cv2.setNumThreads(1)
    folder=DEST/tag
    folder.mkdir(parents=True)
    clips={model:book(model) for model in models}
    names=['Input  /  f0','Plane control','Solid control']
    for name in models:
        names+=[('LTX' if name=='ltx' else 'VACE')+'  /  '+arm for arm in ('Plane','Solid')]
    data={}
    w,h=264,198
    sheet=Image.new('RGB',(len(names)*(w+6)+12,55+(h+42)*3),'#F7F8F6')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts/segoeuib.ttf'),18)
    plain=ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts/segoeui.ttf'),16)
    for j,title in enumerate(names):
        draw.text((10+j*(w+6),6),title,font=font,fill='#233745')
    for i,k in enumerate(SHOW):
        (a,lp,hp),(b,lq,hq)=controls(k)
        windows=bbox(lp,lq)
        imgs=[('input',a[0]),('flat',a[-1]),('full',b[-1])]
        for model in models:
            for arm in ARMS:
                r=clips[model][k,11,arm]
                p=ROOT/r['raw']
                assert sha(p)==r['sha']
                imgs.append((model+'_'+arm,decode(p,model)[-1]))
        names2=[]
        for j,(s,rgb) in enumerate(imgs):
            q=0 if j==0 else 64
            target=folder/(k+'_'+s+'.png')
            im=Image.fromarray(rgb).crop(windows[q])
            im.save(target)
            x=10+j*(w+6);y=62+i*(h+42)
            sheet.paste(im.resize((w,h),Image.Resampling.LANCZOS),(x,y))
            names2.append(dict(panel=s,file=target.name,sha=sha(target)))
        v=(lq[-1]==1).sum()
        area=float((lp[-1]==1).sum()/v)
        draw.text((10,y-28),NAME[i],font=font,fill='#00635D')
        draw.text((280,y-27),'f64    /    Projected area of the plane relative to the solid    %.1f%%'%(area*100),font=plain,fill='#465C69')
        data[k]=dict(name=NAME[i],frame=64,seed=11,source=windows[0],output=windows[-1],flat_ratio=area,panels=names2)
    sheet.save(folder/'preview.png')
    save(folder/'crops.json',data)
    print(folder,len(names),'columns',flush=True)

if __name__=='__main__':
    tag,*models=sys.argv[1:]
    assert __debug__ and tag.isalnum() and models in [['ltx'],['ltx','vace']]
    paper(tag,models)
