"""Plot actual frame samples and native sampling brackets from the calibration ledger."""
from rhythm_real import read,sha,DEST,np,sys,Path,output
from PIL import Image,ImageDraw,ImageFont


def draw(src,dest):
    times=read(DEST/src/'times.json')
    table=DEST/times['sources']['base']/'measurements.json'
    assert times['sources']['hashes']['measurements.json']==sha(table)
    rows=read(table)
    data={mode:[(r['key'],r['attach_windows'][-1]) for r in rows
                if r['mode']==mode and 'fraction' in r['attach_windows'][-1]]
          for mode in ('real','ray1','prior')}
    assert [len(v) for v in data.values()]==[5,11,11]
    font=Path('C:/Windows/Fonts/msyh.ttc')
    assert font.is_file()
    canvas=Image.new('RGB',(1460,760),'#fafbfd')
    ink='#112b47'; dim='#486177'; grid='#dbe3ea'; teal='#00796b'; blue='#235abb'; orange='#ae4d17'
    g=ImageDraw.Draw(canvas)
    def text(x,y,s,size=20,color=ink,anchor='lm'):
        g.text((x,y),s,font=ImageFont.truetype(str(font),size),fill=color,anchor=anchor)
    text(52,52,'夹稳后，控制轨迹在前 0.2 秒走得更少',35)
    text(52,103,'实拍 5 条与 ray1 控制 11 条。每条按自身约 0.6 秒时的位移归一，比较屏幕上的移动节奏。',22,dim)
    g.rounded_rectangle((43,152,813,649),radius=18,fill='white')
    g.rounded_rectangle((835,152,1419,649),radius=18,fill='white')
    text(73,189,'实拍各条轨迹与控制范围',24)
    text(865,189,'到窗口位移一半的时间',24)
    x=lambda t:125+1040*t
    y=lambda r:574-316*r
    for i in range(7):
        tx=x(i*.1)
        g.line((tx,240,tx,574),fill=grid)
        text(tx,599,f'{i*.1:.1f}',17,dim,'mm')
    for i in (0,.25,.5,.75,1):
        g.line((125,y(i),750,y(i)),fill=grid)
        text(113,y(i),f'{i:.0%}',16,dim,'rm')
    curves=[]
    for key,z in data['ray1']:
        t=np.array(z['time_series_s'])
        d=np.array(z['norm_R'])
        curves.append(d/d[-1])
    cap=np.max(curves,axis=0); base=np.min(curves,axis=0)
    gridpt=lambda p:[(x(i),y(j)) for i,j in zip(t,p)]
    g.polygon(gridpt(cap)+gridpt(base)[::-1],fill='#b4cffb')
    g.line(gridpt(np.median(curves,axis=0)),fill=blue,width=4)
    for key,z in data['real']:
        nt=np.array(z['time_series_s'])
        v=np.array(z['norm_R'])
        color=orange if key.startswith('fork') else teal
        pts=[(x(i),y(j)) for i,j in zip(nt,v/v[-1])]
        g.line(pts,fill=color,width=2)
        for px,py in pts:
            g.ellipse((px-3,py-3,px+3,py+3),fill=color)
    text(430,627,'距夹稳或挂接的时间（秒）',17,dim,'mm')
    for i,(name,color) in enumerate([('实拍筷夹',teal),('实拍叉取',orange),('ray1',blue)]):
        xx=450+i*116
        g.line((xx,188,xx+17,188),fill=color,width=4)
        text(xx+24,188,name,17,color)
    xp=lambda t:1040+(t-.2)*1120
    for moment in (.2,.3,.4,.5):
        tx=xp(moment)
        g.line((tx,228,tx,581),fill=grid)
        text(tx,599,f'{moment:.1f}',17,dim,'mm')
    vals=[(key.split('_')[1],z['passage_s'][1],orange if key.startswith('fork') else teal)
          for key,z in sorted(data['real'],key=lambda k:k[1]['passage_s'][1][0])]
    vals += [(label,times[mode]['attach']['median_passage_s'][1],c) for mode,label,c in
             [('real','实拍中位数',ink),('prior','原控制中位数',dim),('ray1','ray1 中位数',blue)]]
    for n,(key,p,color) in enumerate(vals):
        yy=247+42*n+(18 if n>=5 else 0)
        text(866,yy,key,19,color)
        x0,x1=xp(p[0]),xp(p[1])
        g.rounded_rectangle((x0,yy-6,x1,yy+6),radius=6,fill=color)
    text(1190,627,'相邻两次采样给出的时间区间（秒）',17,dim,'mm')
    text(52,690,'蓝色带为控制的最小到最大比例，蓝线为中位数。圆点代表实拍的有效观测。右图横条表示采样区间。',19,dim)
    text(52,725,'当前结果只描述开发样本。真实视频的完整有效轨迹为筷夹 4 条、叉取 1 条。未测生成成片。',19,dim)
    canvas.save(dest/'rhythm.png')
    output(dest/'chart.json',dict(ledger=src,ledger_sha256=sha(DEST/src/'times.json'),
                                  script_sha256=sha(Path(__file__)),chart_sha256=sha(dest/'rhythm.png')))


if __name__=='__main__':
    assert len(sys.argv)==3 and all(k.isidentifier() for k in sys.argv[1:])
    work=DEST/sys.argv[2]
    work.mkdir(parents=True)
    draw(sys.argv[1],work)

