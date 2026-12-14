"""Locked source interventions. Export the full set of final crops without recompositing."""
import base64
from io import BytesIO
from PIL import Image
from paper_effects14 import *
from paper_pack14 import control_path

ORDER=['keep_photo','no_ambient','full']
TITLE=['原位保留原食物','旧底图','新底图']
CASES=['土豆角 · 叉取','西兰花 · 叉取','菠萝 · 叉取','烤土豆 · 叉取','鸡肉 · 叉取','香肠 · 叉取','西兰花 · 筷夹','菠萝 · 筷夹','土豆角 · 勺托','菠萝 · 勺托']
assert ACTIONS==['potato_fork','broccoli_fork','pineapple_fork','roast_fork','chicken_fork','sausage_fork',
                 'broccoli_chopsticks','pineapple_chopsticks','potato_spoon','pineapple_spoon']

def crop(target):
    y,x=np.nonzero(target)
    side=int(np.ceil(1.55*max(1+np.ptp(x),1+np.ptp(y))/10)*10)
    assert 0<side<=480
    p=int(np.clip(round((x.min()+x.max()+1-side)/10)*5,0,640-side))
    q=int(np.clip(round((y.min()+y.max()+1-side)/10)*5,0,480-side))
    box=(p,q,p+side,q+side)
    assert p<=x.min()<=x.max()<p+side and q<=y.min()<=y.max()<q+side
    return box

def thumb(im,box,dest):
    f=Image.fromarray(im).crop(box)
    assert f.width==f.height
    with dest.open('xb') as o: f.save(o,'PNG')
    return '<img alt="{}" src="data:image/png;base64,{}">'.format(dest.stem,base64.b64encode(dest.read_bytes()).decode('ascii'))
def pretty(v):
    return f'{float(v):.3f}' if v!='' else '不可测'

def run(dest):
    assert not dest.exists()
    root=P/'supplement/lsource'
    receipt=read(root/'receipt.json')
    assert sha(root/'cases.csv')==receipt['sha256']['cases.csv']
    with (root/'cases.csv').open(encoding='utf-8-sig',newline='') as f:
        scores={r['key']:r for r in csv.DictReader(f)}
    assert len(scores)==10
    tasks={(r['task']['key'],r['task']['arm']):r for r in collect(['archive','p14r'])
           if r['task']['model']=='ltx' and r['task']['part']=='paired' and r['task']['arm'] in ORDER}
    assert len(tasks)==30
    dest.mkdir(parents=True)
    html=[];rows=[]
    for k,name in zip(ACTIONS,CASES,strict=True):
        d=read(P/'source/measure/cache1'/(k+'.json'))['inputs']
        cache=P/'source/measure'/d['cache']
        assert sha(cache)==d['cache_sha256']
        z=np.load(cache,allow_pickle=False)
        b=crop(z['target'])
        frame640=thumb(z['photo'],b,dest/(k+'_input.png'))
        frames=[];desc=[]
        assert len({tasks[k,a]['task']['prompt'] for a in ORDER})==1
        for a,title in zip(ORDER,TITLE,strict=True):
            path=control_path(a,k)/'control.npz'
            assert sha(path)==d['controls'][a]
            q=tasks[k,a];raw=ROOT/q['raw']
            assert q['task']['seed']==11 and sha(raw)==q['sha']
            with np.load(path,allow_pickle=False) as u:
                assert np.array_equal(u['xor'][0],z['photo'])
                last=np.bitwise_xor.reduce(u['xor'],axis=0)
                assert last.shape==(480,640,3)
            out=decode(raw,'ltx',False)
            left=thumb(last,b,dest/(k+'_'+a+'_condition.png'))
            right=thumb(out[64],tuple(x*6//5 for x in b),dest/(k+'_'+a+'_raw.png'))
            beta=scores[k]['beta_'+a]
            frames.append(left+right)
            desc.append('<span>'+title+' · β '+pretty(beta)+'</span>')
            rows.append(dict(key=k,name=name,arm=a,seed=11,view='f64',box_640=b,raw=q['sha'],input=d['controls'][a],
                             beta_f55_64=beta,donors=scores[k]['donors'],reason=scores[k]['reason']))
        html.append('<article><h2>'+name+'</h2><div class="names"><b>原图</b>'+''.join(desc)+'</div><div class="sheet">'+frame640+''.join(frames)+'</div></article>')
    dumpcsv(dest/'inputs.csv',rows)
    header="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>取走后原位置露出了什么？ · FoodStateEdit</title>
<style>
body{background:#f6f7f4;color:#152c3b;margin:22px auto;max-width:1520px;width:96%;font:16px/1.5 'Segoe UI','Microsoft YaHei',sans-serif}
h1{font-size:31px;margin:5px 0}h2{font-size:17px;margin:0 0 9px}b{color:#006b66}p{margin:4px 0 12px;max-width:85ch}
section{overflow-x:auto}article{min-width:930px;background:white;padding:14px;margin:0 0 15px;border:1px solid #dde5e5;border-radius:8px}
.names,.sheet{display:grid;grid-template-columns:repeat(7,1fr);gap:4px;text-align:center;font-size:14px}
span{grid-column:span 2;color:#3c5a68;font-weight:600}span:last-child{color:#006b66}
img{width:100%;height:auto;cursor:zoom-in}#big{width:80vmin;height:auto;cursor:zoom-out}
dialog{padding:6px;border:0;background:white;border-radius:6px}dialog::backdrop{background:#000a}button{cursor:pointer}
aside{font-size:14px;position:sticky;top:0;padding:6px 0 10px;z-index:1;background:#f6f7f4;color:#1e5553}
</style>
<b>FOODSTATEEDIT　/　LTX-2.5　/　SEED 11</b><h1>取走后，原位置露出了什么？</h1>
<p>每行固定一张原图、一套动作和同一句提示词。第一组故意把食物留在底图中，检验控制里的错误会不会传到视频里。旧底图和新底图都移除了食物。两者对照才检验这一步补全算法的作用。</p>
<p>β 衡量第 55–64 帧原位置的色差沿原图方向还剩多少。原图为 1。相同色调也能得到高值，不能把 β 当作残留比例。香肠的盘面参考只有 21 像素，不足 128，保留全部画面并标明缺测。</p>
<aside>第 64 帧　·　每组左图为控制，右图为原始解码　·　点击图像放大，再点关闭</aside><section>"""
    footer="""</section><dialog><img id="big"></dialog><script>
const modal=document.querySelector('dialog'),big=document.getElementById('big');
document.querySelectorAll('article img').forEach(im=>im.onclick=()=>{big.src=im.src;big.alt=im.alt;modal.showModal()});
modal.onclick=()=>modal.close();
</script></html>"""
    with (dest/'source.html').open('x',encoding='utf8') as out:
        out.write(header+''.join(html)+footer)
    save(dest/'manifest.json',dict(sha256={f.name:sha(f) for f in dest.iterdir()},script=sha(Path(__file__))))
    print('matched decodes',len(rows),'crops',len(list(dest.glob('*.png'))),flush=True)
if __name__=='__main__':
    _,tag=sys.argv
    assert __debug__ and tag.isalnum()
    cv2.setNumThreads(1)
    run(P/'article/assets'/tag)
