"""Material-space diagram of the actual 12-sided tool mesh. No rendered motion or change to any scene."""
from tip_patch_data import np,sys,save,run,H,MU,W_MM
from tip_patch_mesh import probes,cast,patch,describe
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path


def plot(d,out):
    font=Path('C:/Windows/Fonts/msyh.ttc')
    assert font.is_file()
    im=Image.new('RGB',(1500,1070),'#f8fafc')
    draw=ImageDraw.Draw(im)
    colors=['#087165','#4692b6','#d98128','#b72e4d']
    ink='#122d47'; gray='#475e72'
    def text(x,y,value,size=20,color=ink,anchor='lm'):
        draw.text((x,y),value,font=ImageFont.truetype(str(font),size),fill=color,anchor=anchor)
    text(48,52,'土豆角的候选压力区主要落在筷子圆头',34)
    text(48,104,'每个点代表一条径向探测线。颜色表示筷子外法向与食物内法向的夹角。',22,gray)
    for i,label in enumerate(('≤ 10°','10° 至 21.8°','21.8° 至 43.6°','> 43.6°')):
        x=55+i*260
        draw.rectangle([x,143,x+20,163],fill=colors[i])
        text(x+35,153,label,20)
    text(1106,153,'灰底为圆头，白底为杆身',19,gray)
    metadata=[]
    for j in (0,1):
        z=probes(d,j,48)
        old=cast(d,z,0.)
        for k in (0,1):
            t=old if not k else cast(d,z,1.)
            q=patch(d,z,t,old,'mesh',H if not k else 0.)
            stats=describe(q)
            metadata.append(dict(side=j,eta=k,measurement=stats))
            np.savez_compressed(out/f'side{j}_eta{k}.npz',**q)
            s=q['s']*W_MM
            angle=np.rad2deg(np.angle(np.exp(1j*(q['theta']-j*np.pi))))*(2*j-1)
            assert s.min()>=-2.25 and s.max()<=1.25 and angle.min()>=-50 and angle.max()<=70
            x=40+728*j
            y=191+381*k
            draw.rounded_rectangle((x,y,x+697,y+362),radius=16,fill='white')
            title=['固定筷','活动筷'][j]+['，原形变的 0.125 mm 邻近区','，完全回弹后的重叠区'][k]
            text(x+24,y+30,title,21)
            text(x+674,y+30,f"{stats['area_mm2']:.2f} mm²",22,ink,'rm')
            X=lambda val:x+80+(val+2.25)*168
            Y=lambda val:y+58+(70-val)*2.
            draw.rectangle((X(-2.25),Y(70),X(0),Y(-50)),fill='#edf1f5')
            for tick in (-2,-1.5,-1,-.5,0,.5,1):
                a=X(tick)
                draw.line((a,Y(-50),a,Y(70)),fill='#bacad8' if tick else '#536c84',width=1 if tick else 2)
                text(a,y+315,f'{tick:g}',16,gray,'mm')
            for tick in (-40,-20,0,20,40,60):
                b=Y(tick)
                draw.line((X(-2.25),b,X(1.25),b),fill='#d4dfe8')
                text(x+65,b,f'{tick}°',16,gray,'rm')
            idx=np.searchsorted([10.,np.rad2deg(np.arctan(MU)),np.rad2deg(2.*np.arctan(MU))],q['alpha_deg'])
            for a,b,c in zip(s,angle,idx,strict=True):
                px,py=X(a),Y(b)
                draw.ellipse((px-2.3,py-2.3,px+2.3,py+2.3),fill=colors[c])
            text(x+370,y+344,'距圆头与杆身交界的轴向位置（mm）',16,gray,'mm')
    text(48,987,'纵轴为指向另一根筷子的径向偏角。上排只表示足够接近，实测两侧最小间隙分别为 0.057 和 0.091 mm。',20,ink)
    text(48,1029,'下排是假设回弹的几何重叠，未计算新的局部变形。夹角大于 43.6° 时，两侧原法向的摩擦锥没有非零公共方向。',20,gray)
    im.save(out/'patches.png')
    save(out/'measurements.json',metadata)


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],plot)

