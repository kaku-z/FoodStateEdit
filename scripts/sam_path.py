"""Trace an existing SAM3 click to its exact selected control and decoded LTX video."""
from carry_media import BASE,OUT,sha,NAMES,TYPE,np,cv2,subprocess,sys,read,save,copy,Image,ImageDraw,label,viewport,crop,scale,sha256,Path
from decode_click_scene import region
from surface_trace import decode,load
import json

C=BASE/'click'
O=OUT/'click_observations'
P=OUT/'ltx_click_input'
S=Path(__file__).resolve().parent
FRAMES=[21,30,38,46,54,64]


def observed(row,folder):
    i=row['id']
    name=row['name']
    origin=C/'measurements'/i
    spec=read(origin/'selection.json')
    p=OUT/'click_inputs'/spec['request']['file']
    a=O/(i+'.npz')
    assert p.name==i+'.png' and sha(p)==spec['request']['sha256'] and sha(a)==spec['ans_sha']
    assert np.array_equal(np.asarray(Image.open(origin/'photo.png')), np.asarray(Image.open(p)))
    data=read(O/'completed.json')
    assert data['script_sha']==sha(S/'observe_click_scene.py')
    r,=[x for x in data['rows'] if x['file']==i+'.png']
    assert r['arrays_sha']==sha(a)
    xy=row['click']
    assert xy==spec['request']['xy']
    obs=load(a)
    photo=np.asarray(Image.open(p))
    parts=np.stack([region(m,xy) for m in obs['instances']])
    px=parts.sum((1,2))
    ok=(px>150)&(px<.09*480*640)
    assert ok.any() and obs['scores'].tolist()==spec['scores'] and px.tolist()==spec['areas']
    j=int(np.argmax(np.where(ok,obs['scores'],-np.inf)))
    assert j==spec['candidate']==row['candidate']
    sel=parts[j]
    assert np.array_equal(sel,np.asarray(Image.open(origin/'target.png'))>0)
    scene=C/'inputs'/i
    identity=read(scene/'identity.json')
    assert all(sha(scene/k)==identity[k] for k in ['scene.npz','surface.npz'])
    x=load(scene/'scene.npz')
    assert np.array_equal(x['photo'],photo) and np.array_equal(x['target'],sel)
    folder.mkdir()
    copy(p,folder/'photo.png')
    copy(origin/'target.png',folder/'selected.png')
    def outline(mask):
        im=photo.copy()
        contour=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(im,contour,-1,(5,34,40),3,cv2.LINE_AA)
        cv2.drawContours(im,contour,-1,(85,255,218),1,cv2.LINE_AA)
        cv2.circle(im,xy,5,(3,45,55),-1,cv2.LINE_AA)
        cv2.circle(im,xy,3,(255,255,255),-1,cv2.LINE_AA)
        return im
    for t in range(3):
        Image.fromarray(outline(parts[t])).save(folder/f'c{t}.png')
    return dict(name=name,id=i,cn=NAMES[name],click=xy,px=px.tolist(),score=spec['scores'],candidate=j,
                iou=row['selected_IoU'],admissible=ok.tolist(),sha_photo=sha(p),sha_cache=sha(a),runs=[]),photo,sel,identity,outline(sel)


def trace(m,d,photo,sel,identity,outline,folder):
    key=m['key']
    tool=key.split('_')[1]
    q=BASE/m['from_dir']
    assert q==C/'grid'/(d['id']+'_'+tool)
    plan=read(q/'complete.json')
    assert plan['request']==identity and plan['tool']==tool
    assert plan['control_sha256']==m['condition_sha']==sha(q/'control.npz')
    frames=load(q/'control.npz')
    labels=frames['labels']
    assert labels.shape==(65,480,640) and labels.dtype==np.uint8 and np.array_equal(labels[0]==1,sel)
    assert np.all((labels==1).any((1,2)))
    assert np.count_nonzero((labels[-1]==1)&sel)==0
    ctrl=P/key/'planned.mp4'
    run=OUT/'ltx_click/planned'/key/'11'
    raw=run/'raw.mp4'
    receipt=read(run/'complete.json')
    assert receipt['first_sha256']==m['first_sha256']==sha(P/key/'first.png')
    assert receipt['case']==key and receipt['prompt']==m['prompt'] and receipt['seed']==11
    assert receipt['layout_sha256']==[sha(ctrl)]==[m['control']['sha256']]
    assert receipt['raw_sha256']==sha(raw)
    assert [receipt[k] for k in ('width','height','frames','fps')]==[768,576,65,24]
    original=np.bitwise_xor.accumulate(frames['xor'],axis=0)
    assert np.array_equal(original[0],photo)
    video=decode(raw)
    layout=np.stack([scale(f) for f in original])
    assert sha256(layout.tobytes()).hexdigest()==m['control']['rgb_sha256']
    assert np.array_equal(layout[0],np.asarray(Image.open(P/key/'first.png')))
    boxes=[viewport([labels],int(i)) for i in range(65)]
    # One constant crop size across the entire action. Both rows use identical coordinates.
    w=max(int(b[2]-b[0]) for b in boxes)
    h=w*3//4
    centers=np.array([(a[:2]+a[2:])*.5 for a in boxes])
    xy=np.clip(5*np.rint((centers-.5*np.array([w,h]))/5).astype(int),0,[640-w,480-h])
    window=np.column_stack([xy,xy+[w,h]])
    width=w*6//5
    height=width*3//4
    assert width%4==0 and width<=layout.shape[2] and height<=layout.shape[1]
    sheet=Image.new('RGB',(width*10,height*14),'#f5f5ef')
    for i,b in enumerate(window):
        for j,u in enumerate([layout[i],video[i]]):
            img=crop(u,b,width)
            assert img.size==(width,height)
            sheet.paste(img,(width*(i%10),height*(2*(i//10)+j)))
    sheet.save(folder/(tool+'.png'),compress_level=2)
    copy(raw,folder/(tool+'.mp4'))
    reference=crop(outline,window[0],width)
    reference.save(folder/(tool+'_reference.png'))
    line=dict(key=key,kind=tool,cn=TYPE[tool],w=width,h=height,box=window.tolist(),
              sha_control=sha(q/'control.npz'),sha_layout=sha(ctrl),sha_raw=sha(raw),
              at_rest_xor=int(np.count_nonzero((labels[0]==1)^sel)),
              final_label_over_original=int(np.count_nonzero((labels[-1]==1)&sel)))
    d['runs'].append(line)
    print(key,tool,width,'SAM3 to initial label error',line['at_rest_xor'],'verified LTX',line['sha_raw'][:12],flush=True)
    return [crop(outline,window[0],324),crop(layout[38],window[38],324),crop(video[38],window[38],324),
            crop(video[64],window[64],324),crop(video[64],window[0],324)]


def main():
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    hub=BASE/sys.argv[1]
    assert hub.parent==BASE
    hub.mkdir()
    photos=read(C/'overlap.json')['rows']
    hints=read(P/'protocol.json')['cases']
    runs=read(C/'grid/attempts.json')['rows']
    assert len(photos)==6 and len(hints)==11 and len(runs)==18
    data=[]
    grid={}
    for row in photos:
        folder=hub/row['id']
        item,img,sel,identity,outlined=observed(row,folder)
        data.append(item)
        for m in hints:
            if m['key'].split('_')[0]==row['name']:
                grid[m['key']]=trace(m,item,img,sel,identity,outlined,folder)
        keys={r['kind'] for r in item['runs']}
        assert keys=={r['tool'] for r in runs if r['sample']==item['id'] and r['status']=='control'}
        item['failed']=[TYPE[r['tool']] for r in runs if r['sample']==item['id'] and r['status']=='planning_failed']
        assert len(keys)+len(item['failed'])==3
    copy(S/'sam_to_lift.html',hub/'index.html')
    save(hub/'runs.json',data)
    js=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (hub/'runs.js').write_text('const plates='+js,encoding='utf8')
    chosen=['potato_fork','pineapple_spoon','broccoli_chopsticks','roast_fork']
    page=Image.new('RGB',(1740,1356),'#f6f6ef')
    d=ImageDraw.Draw(page)
    label(d,36,28,'FOODSTATEEDIT     /     SAM3     +     MoGe     +     LTX-2.5',23,'#176a60',True)
    label(d,36,77,'点中的这一块，离盘后还认得出来吗？',42,'#182f34',True)
    for a,title in enumerate(['原图   ·   SAM3 选区','f38   ·   运动控制','f38   ·   模型输出','f64   ·   跟随负载','f64   ·   回看原位']):
        label(d,36+334*a,156,title,23,'#2d615f',True)
    for i,key in enumerate(chosen):
        food,tool=key.split('_')
        y=207+275*i
        label(d,36,y,NAMES[food]+'  /  '+TYPE[tool],20,'#0b5251',True)
        for j,tile in enumerate(grid[key]):
            page.paste(tile,(36+334*j,y+26))
    label(d,36,1315,'白点为模拟点击，青线为单点分割。中间两列共用同一裁剪，最后两列取自同一成片。仅展示开发照片中的四个动作。',19,'#496467')
    page.save(hub/'compare.jpg',quality=98,subsampling=0)


if __name__=='__main__':
    main()
