"""Compare the matched 14-frame start of the lift in the plan and decoder."""
from pickup_atlas import D, read, np, json, sys, escape

A=D/'rhythm'
NAMES={'potato_fork':'土豆角 · 叉','broccoli_fork':'西兰花 · 叉','pineapple_fork':'菠萝 · 叉','roast_fork':'烤土豆 · 叉',
       'chicken_fork':'鸡肉 · 叉','sausage_fork':'香肠 · 叉','broccoli_chopsticks':'西兰花 · 筷','pineapple_chopsticks':'菠萝 · 筷',
       'potato_spoon':'土豆角 · 勺','pineapple_spoon':'菠萝 · 勺','s07_fork':'炖牛肉 · 叉','s08_fork':'炸鸡 · 叉'}
PALETTE=('#906040','#078266','#204287')
INK='#173b38'


def study(root,dirs,summary):
    rows=[read(root/x/'summary.json')['cases'] for x in dirs]
    keys=[v['key'] for v in rows[0]]
    assert all([v['key'] for v in group]==keys for group in rows)
    pairs=read(summary)
    if root==A:
        pairs=pairs['paired']
    common=pairs['raw_bound_minus_old']['28']
    records=[]
    for i,k in enumerate(keys):
        raw=[x[i]['raw'] for x in rows]
        before,after=raw[0],raw[-1]
        if before['status']=='observed' and after['status']=='observed':
            line=dict(key=k,kind='read',values=[])
            for m in [0,len(rows)-1]:
                r=raw[m]
                e=r['clocks']['28']
                p=rows[m][i]['geometry']['clocks']['28']
                y=np.array(e['displacement_R'])
                assert len(y)==15 and np.isfinite(y).all() and y[-1]>=.25
                q=y/y[-1]
                assert np.max(abs(q[[2,5,10,14]]-e['fraction']))<1.e-7
                line['values'].append(dict(curve=q.tolist(),absolute=y.tolist(),plan=p['fraction'],
                                          flags=r['flags'],onset=e['onset'],half=e['half']))
            change=line['values'][1]['curve'][5]-line['values'][0]['curve'][5]
            assert abs(common['per_case_delta'][k][2]-change)<1.e-7
            records.append(line)
        else:
            assert k in pairs['omitted']
            records.append(dict(key=k,kind='missing'))
    ok=[r for r in records if r['kind']=='read']
    assert [r['key'] for r in ok]==common['keys'] and len(ok)>0
    a={f:np.array([[item[f] for item in r['values']] for r in ok]) for f in ['curve','absolute','plan']}
    reported={f:np.median(z,axis=0).tolist() for f,z in a.items()}
    reported['median_abs_gain_5']=float(np.median(a['absolute'][:,1,5]-a['absolute'][:,0,5]))
    reported['positive_abs_gain_5']=int(np.sum(a['absolute'][:,1,5]>a['absolute'][:,0,5]))
    reported['abs_gain_last']=float(np.median(a['absolute'][:,1,-1]-a['absolute'][:,0,-1]))
    reported['n']=common['n']
    reported['median_delta']=common['median_delta']
    reported['count']=len(records)
    reported['cases']=records
    return reported


def figure(main,transfer,real,path):
    W=1250
    H=611
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">',
       '<title>同一条空间路径，夹稳后前十四帧的屏幕位移进度</title>',
       '<rect width="100%" height="100%" fill="#fdfdfa"/>',
       '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, sans-serif" fill="#173b38">']
    def text(x,y,v,size=16,color=INK,weight=400,align='start'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(v))}</text>')
    def line(x,y,a,b,col='#cfdbd7',weight=1):
        s.append(f'<path d="M{x},{y}L{a},{b}" stroke="{col}" stroke-width="{weight}" fill="none"/>')
    def dot(x,y,r,c):
        s.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="white" stroke-width="1.2" fill="{c}"/>')
    text(39,44,'前 0.6 秒，食物在画面中走了多远？',26,INK,650)
    for i,name in enumerate(['原节奏','提前起步并延长减速','实拍参考 · 5 段']):
        x=(46,190,442)[i]
        dot(x,84,6.5,PALETTE[i])
        text(x+13,90,name,17,PALETTE[i],600)
    text(39,132,f'LTX-2.5 成片  /  {main["n"]} 组可配对动作的中位数',16,'#52665f')
    X=lambda k:81+530*k/.60
    Y=lambda v:478-296*v
    for r in [0,.25,.5,.75,1.]:
        text(71,Y(r)+5,f'{100*r:.0f}%',15,'#61716a',400,'end')
        line(X(0),Y(r),X(.6),Y(r))
    for t in [0.,.1,.2,.3,.4,.5,.6]:
        text(X(t),502,f'{t:.1f}',15,'#61716a',400,'middle')
    text(345,540,'自 f28 或实拍标记时刻起的秒数',15,'#52665f',400,'middle')
    line(X(5/24),Y(0),X(5/24),Y(1),'#87a99a',1.5)
    for i,vals in enumerate(main['curve']):
        points=' '.join(f'{X(j/24):.2f},{Y(v):.2f}' for j,v in enumerate(vals))
        s.append(f'<polyline points="{points}" stroke="{PALETTE[i]}" stroke-width="3.5" fill="none"/>')
        for j,v in enumerate(vals):
            dot(X(j/24),Y(v),5.8 if j==5 else 3.4,PALETTE[i])
    for t,v in zip(real['median_time_s'],real['median_fraction'],strict=True):
        dot(X(t),Y(v),6,PALETTE[2])
    text(655,42,'起步 5 帧后的相对进度',22,INK,650)
    text(655,69,'同一画面的两种节奏，以各自第 14 帧位移为 100%',15,'#52665f')
    line(635,24,635,557)
    limit=max(.35,1.1*max(v['curve'][5] for c in [main,transfer] for r in c['cases'] if r['kind']=='read' for v in r['values']))
    for c,y,lab in [(main,102,'参与调速的路径'),(transfer,411,'未参与调速的路径')]:
        text(655,y,lab,15,'#52665f',600)
        for j,r in enumerate(c['cases']):
            yy=y+j*34+28
            text(655,yy,NAMES[r['key']],16)
            if r['kind']=='missing':
                text(819,yy,'不可测',15,'#536961')
            else:
                a,b=r['values']
                u,v=a['curve'][5],b['curve'][5]
                x1,x2=[810+226*p/limit for p in (u,v)]
                line(810,yy-5,1036,yy-5,'#dfe7e4',2)
                line(x1,yy-5,x2,yy-5,'#8cbcb0',3)
                dot(x1,yy-5,5.3,PALETTE[0])
                dot(x2,yy-5,5.3,PALETTE[1])
                text(1052,yy,f'{u:.1%} → {v:.1%}',16,INK)
                if a['flags'] or b['flags']:
                    text(1215,yy,'*',18,'#945230',600)
    text(39,588,'按可跟踪食物点的净位移计算。参考视频与照片未配对。',15,'#50665f')
    text(655,588,'* 有跟踪稳定性警告。未测食物重量、三维速度或人眼自然度。',15,'#50665f')
    s.append('</g></svg>')
    path.write_text(''.join(s),encoding='utf8')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    real=read(A/'phase_a/times.json')['real']['attach']
    fit=study(A,['decoded_old_b','decoded_bound_a'],A/'decoded_bound_a/summary.json')
    ext=A/'decoded_transfer_a'
    test=study(ext,['old','bound'],ext/'pairs.json')
    d=D/sys.argv[1]
    d.mkdir()
    (d/'paired.json').write_text(json.dumps(dict(main=fit,transfer=test,real=real),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    figure(fit,test,real,d/'clock.svg')
    for r in [fit,test]:
        print('coverage',r['n'],r['count'],'plan',[x[1] for x in r['plan']],'raw',[x[5] for x in r['curve']],'absolute',[x[5] for x in r['absolute']],'paired_delta',r['median_delta'])
