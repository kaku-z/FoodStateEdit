"""Assemble a self-contained offline presentation. No encoding or modification of any experiment output."""
import sys, json, hashlib, shutil, csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from html import escape

SCRIPTS=Path(__file__).resolve().parent
ROOT=SCRIPTS.parent
D=ROOT/'outputs/pickup_transfer_20261213'
OUT=ROOT/'outputs/pickup_contact_20261213'
DOC=ROOT/'docs'
PHOTO_GROUPS=('timing','transfer','contact','view','shape','extend','more','relief','ambient','source_vace','pinch','selection','glint','floor','skewer','band')
LATEST='''<div class="prompts"><div><b>先看这一口怎么选</b><p>点选同一盘里不同的西兰花，比较原图、遮挡和生成结果。</p>
<a href="same_plate/motion2/index.html">几何动作逐帧演示</a>　<a href="same_plate/index.html">同一盘点三朵</a>　<a href="selection/index.html">SAM3 选区与 11 段成片</a>　<a href="clicks/index.html">换 96 个点击位置</a>　<a href="parts/index.html#selection">烤土豆三路对照</a></div>
<div><b>再看动作与遮挡</b><p>夹点、观察角度、速度与露出一起调整，分别交给两个模型生成。</p>
<a href="carry/index.html">10 组双模型对照</a>　<a href="parts/index.html#floor">筷尖</a>　<a href="parts/index.html#skewer">叉齿</a>　<a href="parts/index.html#glint">勺面</a></div></div>'''
CARDS=[
 ('selection','roast_fork',44,'从点击选区追到抬升','同一点、三种处理，试着让烤土豆右侧的焦边一起离盘。'),
 ('floor','broccoli_chopsticks',42,'两根筷尖能否同时夹住？','在受力约束下重选接触位置，比较花冠、果块与土豆角。'),
 ('skewer','chicken_fork',56,'叉头会挡住辨认特征吗？','保持食物姿态和运动完全相同，重新找叉齿的插入方向。'),
 ('glint','pineapple_spoon',48,'勺面的高光随动作变化吗？','按反射光线先遇到的表面计算勺面明暗。'),
 ('band','pineapple_spoon',54,'增强原图明暗能挽回模糊吗？','只在被取走的食物内部处理，不改轮廓与动作。'),
 ('timing','broccoli_chopsticks',33,'怎样从夹紧过渡到抬升？','同一空间路径，比较原节奏、提前起步、提前并减速到末帧。'),
 ('transfer','potato_spoon',41,'同一条速度曲线能直接套吗？','在勺托和另外两张开发照片上，按各自路径限制手部和食物的速度变化。'),
 ('contact','pineapple_chopsticks',31,'筷尖夹在哪儿？','先改夹点或勺内支点，再让餐具和食物一同转向。可查看接触力与不满足条件的帧数。'),
 ('pinch','potato_chopsticks',32,'两根筷子需要伸得一样远吗？','同一块土豆角，比较原夹法、错开筷尖与扩大接触。'),
 ('view','pineapple_fork',60,'能否避开颜色相近的背景？','保持取食接触，改变抬起的位置。只展示规划器实际选出的三组变化。'),
 ('relief','pineapple_fork',55,'怎么让食物看起来有厚度？','比较原姿态、转向相机和折中角度，观察果块的正面、侧面和不对称的角。'),
 ('ambient','sausage_fork',64,'原处为什么像贴了一块颜色？','LTX-2.5 上保持餐具和食物的轨迹不变，只换被遮住的底图。观察邻近食物的阴影有没有延续。'),
 ('source_vace','sausage_fork',64,'换模型，留下的痕迹还在吗？','VACE 两个有明显原位残留的例子。放大原处，对照红盘与褐色酱汁。'),
 ('shape','chicken_fork',53,'负载有多厚，原处留下什么？','分别改动同一块的不可见背面和原位置补片。比较锯齿、边缘和原位残留。'),
 ('more','s07_fork',52,'换到炖牛肉和炸鸡','先在每张图上点一次，试三种餐具。保留规划失败的五组与仅给照片的视频。'),
 ('extend','s08_fork',45,'进场与支撑怎样影响外观？','炖牛肉保留支点后再收背面。炸鸡先修复进场，再让更大一面朝向相机。')]
DOCS=[
 ('ONE_PICKUP','单例优化与输入格式'),('CARRY_RETURN','原位置的颜色残留'),
 ('COUPLED_PICKUP','十组联合对照与算法'),('CARRY_CONTRAST','负载明暗的联合测量'),
 ('PINCH_APPROACH','两个筷尖的伸入量'),('RECEIVER_AMBIENT','邻食遮光与露出区'),
 ('RAY_MOTION','从深度不确定性选择转向'),('LIFT_CLOCK','同一空间路径上的速度与急动度'),
 ('RHYTHM','实拍中起步的时间'),('RHYTHM_DECODED','从原始解码视频测运动'),
 ('COM_MARGIN','夹持与支撑'),('FORCE_GRIP','摩擦和力矩约束'),('SEATING_FORCE','勺托支点'),
 ('RELIEF_GEOMETRY','同一条射线上的两种投影差'),('RELIEF_DECODED','顶面与平面图像的可区分程度'),
 ('RELIEF_BALANCE','表面起伏与转角折中'),('RELIEF_CONTACT','筷夹和勺托的折中转角'),
 ('HIDDEN_BACK','不可见背面'),('BED','暴露位置的底图'),('SCREEN_CLEAR','落点与背景'),
 ('PICKUP_TRANSFER','照片与三种餐具的组合'),('SCENE_CHANGES','点选与重建的扰动'),
 ('ENTRY_REPAIR','修正进场'),('ENTRY_RAY','延迟转向'),('OVERHANG','勺托受阻案例'),
 ('FORCE_EXTRA','新照片的夹持约束'),('TIP_PATCH','筷尖接触面与所需握力'),
 ('VISIBLE_FLUX','可见面积与边缘'),('VISIBLE_CONTRAST','固定分母的明暗测量'),
 ('SURFACE_TRACE','共同可见的明暗测量'),('SOURCE_RETURN','源区颜色残留'),('TRACK_RESIDUAL','追踪误差与限制')]


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def digest(p):
    with p.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()


def copy(a,b):
    assert a.is_file() and not b.exists(),(a,b)
    shutil.copyfile(a,b)
    assert digest(a)==digest(b)


def paste(a,b):
    assert a.is_dir() and not b.exists()
    shutil.copytree(a,b)
    for p in a.rglob('*'):
        if p.is_file():
            assert digest(p)==digest(b/p.relative_to(a))


def measurements(mode,base=D):
    s=read(base/'surface_trace'/f'{mode}.json')['means']
    r=read(base/'visible_contrast'/f'{mode}.json')['mean']
    src=base/'source_return'
    link=read(src/mode/'complete.json')
    assert digest(src/link['summary'])==link['sha256']
    a=read(src/link['summary'])['summary']['late']
    model={'ltx':'LTX-2.5','vace':'VACE'}[mode]
    rows=[]
    for stage,word in [('terminal','末帧共同可见'),('persistent','持续共同可见')]:
        v=s[stage]['scores'][mode]
        assert s[stage]['measured']==11 and sum(v['positive_tied_negative'])==11
        rows.append((model+' · '+word,v['baseline']['score'],v['ray1']['score'],
            f"明暗顺序 · {v['positive_tied_negative'][0]} / 11 组上升"))
    rows.append((model+' · 固定原图分母',r['baseline']['J'],r['ray1']['J'],
        f"明暗顺序 · {r['positive_tied_negative'][0]} / 11 组上升"))
    rows.append((model+' · 原位置颜色残留',a['mean']['original'],a['mean']['ray1'],
        f"越低越好 · {a['negative']} / {a['pairs']} 组下降"))
    return rows


def csv_rows(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as s:
        out=csv.writer(s)
        out.writerow(('口径','原姿态','优化转向','说明'))
        out.writerows(rows)


def thumbnail(src,frame,box,target):
    c=cv2.VideoCapture(str(src))
    assert c.isOpened() and 0<=frame<c.get(cv2.CAP_PROP_FRAME_COUNT)
    assert c.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,a=c.read()
    c.release()
    assert ok and a.shape in ((576,768,3),(480,640,3))
    if a.shape==(480,640,3):
        a=cv2.resize(a,(768,576),interpolation=cv2.INTER_LANCZOS4)
    left,top,right,bottom=box
    mid_x,mid_y=.6*(left+right),.6*(top+bottom)
    width=min(768,max(448,round(1.85*(right-left))))
    height=round(width*9/16)
    x,y=int(np.clip(mid_x-width/2,0,768-width)),int(np.clip(mid_y-height/2,0,576-height))
    f=Image.fromarray(a[y:y+height,x:x+width,::-1])
    f.resize((560,315),Image.Resampling.LANCZOS).save(target,quality=94,subsampling=0)


def card(src,img,title,summary,link):
    return f'<a class="tile" href="{src}"><img loading="lazy" alt="{title}" src="{img}"><div><h3>{title}</h3><p>{summary}</p><span>{link} →</span></div></a>'


def add_cards(dest,groups,all_ready):
    cards=[]
    (dest/'covers').mkdir()
    for tag,case,t,title,why in CARDS:
        if tag not in groups:
            continue
        clips=read(dest/'parts'/tag/'data.json')
        s,=[r for r in clips if r['key']==case]
        m=s['clips'][-1]
        movie=dest/'parts'/tag/m['clip']
        assert digest(movie)==m['receipt']['raw_sha256']
        thumbnail(movie,t,s['box'][t],dest/'covers'/f'{tag}.jpg')
        cards.append(card(f'parts/index.html#{tag}',f'covers/{tag}.jpg',title,why,f'{len(clips)} 组对照'))
    if all_ready:
        cards.append(card('results/index.html','results/generated_grid.png','只有照片时会发生什么？',
            '六张开发照片各试三种餐具。查看第一轮的可行范围和点选重建的影响。','查看开发矩阵'))
        cards.append(card('showcase/index.html','covers/surface.png','早期动作与表面条件',
            '三张照片上分别改变轨迹、腕部姿态和局部采样。设定与本页主对照不同。','查看分阶段结果'))
    return ''.join(cards)


def index_documents(root,modes,all_ready):
    folder=root/'methods'
    folder.mkdir()
    li=[]
    latest=[('GEOMETRIC_PICKUP','怎样从一个点算出接触、抬升和露出时间'),('SAM_SELECTION','从一次点击到可见表面'),('PINCH_FLOOR','双筷逐帧接触余量'),('GLINT','勺面光线的首个交点'),
            ('SKEWER_VIEW','减少叉齿遮挡'),('MATERIAL_BAND','补偿表面明暗'),('PICKUP_COMPONENTS','动作与反光在生成视频中的变化')]
    for name,title in (latest if all_ready else [])+DOCS+([('PICKUP_CONTACT','早期三张照片的实验')] if all_ready else []):
        day='20261214' if name.startswith('RELIEF_') or (name,title) in latest or name in ('CARRY_CONTRAST','COUPLED_PICKUP','PINCH_APPROACH','RECEIVER_AMBIENT','CARRY_RETURN','ONE_PICKUP') else '20261213'
        src=DOC/f'{name}_{day}.md'
        copy(src,folder/src.name)
        li.append(f'<li><a href="{src.name}">{title}</a></li>')
    items=[]
    if all_ready:
        for src in ['three_clicks/turn/projection.json','sam_pair1/agreement.json','sam_edge1/visibility.json','sam_model1/report.json',
               'sam_offsets1/summary.json','band_measures/ltx1/summary.json','band_measures/control2/summary.json',
               'floor_ltx1/summary.json','skewer_ltx1/summary.json','selection_ltx1/summary.json','glint_ltx1/summary.json',
               'carry_counts2/paired.csv','carry_counts2/counts.json',
               'carry_contrast/ltx.json','carry_contrast/vace.json','carry_contrast/control.json',
               'carry_rhythm/ltx/summary.json','carry_rhythm/vace/summary.json']:
            name=src.replace('/','_')
            copy(D/src,folder/name)
            items.append(f'<li><a href="{name}">{src}</a></li>')
        for mode in modes:
            p,=list((D/'carry_return'/mode).glob('*/summary.json'))
            name='carry_return_'+mode+'.json'
            copy(p,folder/name)
            items.append(f'<li><a href="{name}">{name}</a></li>')
    for mode in modes:
        for item in ['surface_trace','visible_contrast','track_residual','source_return']:
            p=D/item/f'{mode}.json'
            if item=='source_return':
                p=D/item/read(D/item/mode/'complete.json')['summary']
            dest=folder/(mode+'_'+item+'.json')
            copy(p,dest)
            items.append(f'<li><a href="{dest.name}">{dest.name}</a></li>')
    h='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>计算记录与方法</title><link rel="stylesheet" href="../atlas.css"><nav><strong>FoodStateEdit</strong><a href="../index.html">← 同步播放器</a></nav>
<main><header><h1>计算记录与方法</h1><p>文档为原始 Markdown。下载后可用文本编辑器查看。文档中的复算命令与路径以研究代码库为根目录，原始照片、权重和完整中间缓存没有重复打包。</p></header>
<h2>实验方法</h2><ol>'''+''.join(li)+'''</ol><h2>主实验读数</h2><ul><li><a href="../results.csv">两列测量汇总</a></li><li><a href="../ray/table.csv">各条动作的几何与外观数据</a></li>'''+''.join(items)+'''</ul></main></html>'''
    (folder/'index.html').write_text(h,encoding='utf8')


def main(label,mode,notes):
    assert __debug__ and mode in ['core','finished']
    full=mode=='finished'
    dest=D/label
    assert dest.parent==D and not dest.exists()
    source=D/'ray_lab_both'
    text=notes.read_text(encoding='utf8').strip()
    assert text and '<' not in text
    assert (source/'records.js').is_file()
    assert (D/'parts/index.html').is_file() or not full
    modes=['ltx','vace']
    rows=sum((measurements(k) for k in modes),[])
    body=''.join(f'<tr><td>{m}</td><td>{a:.4f}</td><td>{b:.4f}</td><td>{w}</td></tr>' for m,a,b,w in rows)
    dest.mkdir()
    paste(source,dest/'ray')
    paste(D/'trajectory_panels',dest/'panels')
    copy(D/'segments.js',dest/'segments.js')
    paste(D/'results',dest/'results')
    for m in modes:
        copy(D/f'paired_motion_{m}.mp4',dest/(m+'.mp4'))
    if full:
        paste(D/'parts',dest/'parts')
        paste(D/'carry_gallery',dest/'carry')
        paste(D/'sam_to_lift',dest/'selection')
        paste(D/'three_clicks/show',dest/'same_plate')
        paste(D/'sam_offsets1',dest/'clicks')
        copy(D/'sam_pair1/control.jpg',dest/'sam_before_after.jpg')
        copy(D/'sam_edge1/appearance.jpg',dest/'visible.jpg')
        copy(D/'sam_model1/contact.jpg',dest/'roast.jpg')
        copy(D/'timing_plot/clock.svg',dest/'timing.svg')
        copy(D/'timing_plot/paired.json',dest/'timing.json')
        paste(OUT/'showcase',dest/'showcase')
        copy(OUT/'final_pair.mp4',dest/'early.mp4')
        cards=add_cards(dest,PHOTO_GROUPS,True)
        copy(D/'parts/contact/broccoli_chopsticks/target.png',dest/'covers/surface.png')
    else:
        paste(D/'parts/contact',dest/'parts/contact')
        copy(D/'parts/contact.html',dest/'parts/index.html')
        cards=add_cards(dest,['contact'],False)
    csv_rows(dest/'results.csv',rows)
    index_documents(dest,modes,full)
    for ext in ('css','js'):
        copy(SCRIPTS/f'pickup_atlas.{ext}',dest/f'atlas.{ext}')
    html=(SCRIPTS/'pickup_atlas.html').read_text(encoding='utf8')
    assert html.count('<!--LATEST-->')==1
    html=html.replace('<!--LATEST-->',LATEST if full else '')
    if full:
        cards=card('same_plate/motion2/index.html','same_plate/before_after.jpg','点哪朵就拿哪朵？','三处点击分别走完 SAM3、三维控制与 LTX 生成。拖动滑块看哪一面来自估算。','查看动作原理')+card('selection/index.html','selection/compare.jpg','原图上点的是哪一块？','六张照片，各点一次。看 SAM3 的候选轮廓，再看抬起来的结果。','打开同步图像')+card('clicks/index.html','sam_before_after.jpg','落在不同位置会怎样？','每张照片再点 16 次，共用每次的三个候选。','查看点击实验')+cards
        links='<aside><strong>烤土豆</strong>　<a href="sam_before_after.jpg">初选轮廓</a>　<a href="visible.jpg">焦边可见性</a>　<a href="roast.jpg">成片的原处与叉头</a>　<strong>抬升节奏</strong>　<a href="timing.svg">曲线</a>　<a href="timing.json">读数</a></aside>'
        html=html.replace('<section id="study">','<section id="study">'+links)
    for tag,value in [('MEASUREMENTS',body),('INTERPRETATION',escape(text)),('CARDS',cards)]:
        mark='<!--'+tag+'-->'
        assert html.count(mark)==1 and value
        html=html.replace(mark,value)
    with (dest/'index.html').open('x',encoding='utf8') as f:
        f.write(html)
    print(dest,len(rows),sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()))


if __name__=='__main__':
    cv2.setNumThreads(1)
    main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
