"""Presentation reel. Side-by-side raw frames, matched within a model. No synthesis."""
from paper_crossmodel14 import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,os,functools
W,H=1920,1080
MNAME={'ltx':'LTX-2.5','vace':'Wan2.1-VACE 1.3B','wan22':'Wan2.2-VACE A14B','h3ref':'MiniMax-H3 Ref2VA'}
bg='#F3F5F3';navy='#122F3C';teal='#006F67';ink='#153345';muted='#465E66';gold='#FFE199';white='#FFFFFF'
COLORS=['#00736A','#B1471B','#1C5FAB']
XS=[420,909,1398];YS=[179,596]
width,height=476,357
@functools.lru_cache
def font(pt,b):
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/('segoeuib.ttf' if b else 'segoeui.ttf')),pt)
def txt(d,x,y,content,size=28,co=ink,b=False,anchor='lm'):
    d.text((x,y),str(content),font=font(size,b),fill=co,anchor=anchor)
def image(d,base,im,x,y,w,sites):
    resized=Image.fromarray(im).resize((w,3*w//4),Image.Resampling.LANCZOS)
    base.paste(resized,(x,y))
    for i,(sx,sy) in enumerate(sites):
        u=x+round(sx*w/640);v=y+round(sy*w/640)
        r=14 if len(sites)==3 else 10
        tint=COLORS[i] if len(sites)==3 else teal
        d.ellipse((u-r,v-r,u+r,v+r),outline=white,width=6)
        d.ellipse((u-r+1,v-r+1,u+r-1,v+r-1),outline=tint,width=3)
        if len(sites)==3:
            u+=(-35 if i==0 else 35)
            d.ellipse((u-16,v-16,u+16,v+16),fill=tint,outline=white,width=2)
            txt(d,u,v,chr(65+i),20,white,True,'mm')
def prompt_card(d,y,a,b):
    txt(d,45,y,a,26,navy,True)
    for i,t in enumerate(b): txt(d,45,y+41+i*33,t,23,muted)
def panel(model,keys,orig):
    selection=keys==CHOICE
    base=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(base)
    d.rectangle((0,0,1920,99),fill=navy)
    txt(d,45,48,'Which floret moves?' if selection else 'One bite with a spoon, fork or chopsticks',43,white,True)
    txt(d,1874,47,MNAME[model],37,gold,True,'rm')
    if selection:
        txt(d,45,143,'Input photograph',28,navy,True)
        image(d,base,orig['broccoli'],45,179,344,SITES['broccoli'])
        prompt_card(d,487,'Requested location',['A    Lower left','B    Upper','C    Lower right'])
        prompt_card(d,699,'What to watch',['Which site clears first?','Do the other two florets','stay where they were?'])
        names=['Lower left','Upper','Lower right']
    else:
        txt(d,45,143,'Input photographs',28,navy,True)
        names=['Spoon   /   potato','Fork   /   broccoli','Chopsticks   /   pineapple']
        for i,k in enumerate(keys):
            photo=k.split('_')[0]
            y=179+266*i
            image(d,base,orig[photo],45,y,272,[SITES[photo][0]])
            txt(d,337,y+102,chr(65+i),32,COLORS[i],True)
            txt(d,45,y+228,photo.capitalize(),21,ink,True)
    d.line((401,119,401,955),fill='#BFCDD0',width=2)
    for j,x in enumerate(XS):
        txt(d,x,146,chr(65+j)+'    '+names[j],28,COLORS[j],True)
    for i,y in enumerate(YS):
        d.rectangle((XS[0],y,XS[-1]+width-1,y+height-1),fill=navy)
    txt(d,420,564,'↑    Top row      Photo and prompt',26,navy,True)
    txt(d,1874,564,'↓    Bottom row      Same inputs + 3D pickup plan',26,teal,True,'rm')
    d.line((45,975,1874,975),fill='#BCD0CF',width=2)
    txt(d,45,1016,'FoodStateEdit    /    Development study',23,ink,True)
    txt(d,45,1050,'Seed 11     ·     Same location text in each pair     ·     Markers on input photos only' if selection else 'Seed 11     ·     Prompts specify food and utensil     ·     Markers on input photos only',21,muted)
    return base
def make_reader(path,model):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==24 and cap.get(cv2.CAP_PROP_FRAME_COUNT)==LENGTH[model]
    for _ in range(LENGTH[model]):
        ok,a=cap.read()
        assert ok and a.shape==({'ltx':(576,768),'vace':(480,640),'wan22':(480,640),'h3ref':(768,1024)}[model]+(3,))
        yield cv2.resize(a,(width,height),interpolation=cv2.INTER_AREA)[:,:,::-1]
    assert not cap.read()[0]
    cap.release()

def segment(rows,model,keys,orig,photos):
    base=panel(model,keys,orig)
    n=LENGTH[model];generators=[]
    for i,mode in enumerate(['photo','planned']):
        for j,k in enumerate(keys):
            r,=[r for r in rows if r['key']==k and r['model']==model and r['mode']==mode]
            path=ROOT/r['path']
            assert sha(path)==r['sha256']
            generators.append(make_reader(path,model))
    rgb=[]
    for f,items in enumerate(zip(*generators,strict=True)):
        shot=np.asarray(base).copy()
        for i,a in enumerate(items):
            x=XS[i%3];y=YS[i//3]
            shot[y:y+height,x:x+width]=a
        rgb.append(shot[179:953,420:1874].copy())
    assert len(rgb)==n
    def at(f,message):
        im=base.copy();d=ImageDraw.Draw(im)
        txt(d,1874,1010,message,24,teal,True,'rm')
        txt(d,1874,1048,f'Frame {f:03}   /   {n-1:03}      ·      24 fps',21,muted,False,'rm')
        d.line((1150,1008,1450,1008),fill='#CEDAD8',width=7)
        d.line((1150,1008,1150+int(300*f/(n-1)),1008),fill=teal,width=7)
        vals=np.asarray(im).copy()
        vals[179:953,420:1874]=rgb[f]
        return vals
    part='plate' if keys==CHOICE else 'tools'
    Image.fromarray(at(int(read_indices(model)[60]),'End view')).save(photos/(model+'_'+part+'.png'))
    for _ in range(22): yield at(0,'Starting view')
    for i in range(n): yield at(i,'Original speed')
    for _ in range(20): yield at(n-1,'End view')
    for i in range(n):
        shot=at(i,'Replay at 0.5×')
        yield shot
        yield shot
    for _ in range(25): yield at(n-1,'End view')
def build(folder,dest,models):
    cv2.setNumThreads(1)
    orig=photos()
    with (folder/'clips.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    dest.mkdir()
    output=dest/'comparison.mp4'
    cmd=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-video_size','1920x1080',
        '-framerate','24','-i','pipe:0','-threads','4','-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    chapters=[];n=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        for keys in [CHOICE,FIXED_ORDER[3:6]]:
            for name in models:
                start=n
                for frame in segment(rows,name,keys,orig,dest):
                    writer.stdin.write(frame.tobytes())
                    n+=1
                assert n-start==3*LENGTH[name]+67
                chapters.append(dict(model=name,keys=keys,first=start,last=n-1,seconds=start/24,native_frames=LENGTH[name]))
                print(name,keys,round(n/24,2),flush=True)
        writer.stdin.close()
        assert writer.wait()==0
    cap=cv2.VideoCapture(str(output))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==24 and cap.get(cv2.CAP_PROP_FRAME_COUNT)==n
    cap.release()
    (dest/'chapters.json').write_text(json.dumps(dict(segments=chapters,sha256=sha(output),display='First at actual speed, then half. Only labels and pauses in this comparison. No synthesis.'),indent=2),'utf8')
if __name__=='__main__':
    f=P/'cross'/sys.argv[1]
    build(f,f/sys.argv[2],sys.argv[3:])
