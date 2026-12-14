"""Old annotations are opened only here, after all decisions and exit codes have been sealed."""
from PIL import Image,ImageDraw,ImageFont
from prepare_projected_pickup import np,cv2,sys,sha,save,read,load,picture,OUT
from build_transfer_gallery import NAMES,BASE
from decode_click_scene import region


def overlap(a,b):
    return float((a&b).sum()/(a|b).sum())


def collect(tag,cache):
    root=BASE/tag
    runs=read(root/'attempts.json')
    choices=read(BASE/'click_key.json')
    assert len(runs)==len(choices)==6
    assert read(root/'protocol.json')['raw_sha']==sha(cache/'completed.json')
    data=read(cache/'completed.json')
    report=[]
    canvas=Image.new('RGB',(1272,1255),'#f7f7f3')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,s,color='#132f30',sz=18,bold=False):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',sz)
        draw.text((x,y),s,font=font,fill=color,anchor='lt')
    label(35,30,'FOODSTATEEDIT     /     照片和一个目标点', '#046952',19,True)
    label(35,73,'只点一下，选中的还是同一块吗？',sz=34,bold=True)
    label(35,132,'浅蓝线是原先给定的目标，橙线是这次估计。白点取自原选区最深处，模拟一次位置理想的点击。',sz=20)
    for i,(r,q) in enumerate(zip(runs,data['requests'],strict=True)):
        key=r['name']
        assert key+'.png'==q['file'] and sha(root/(key+'.log'))==r['log_sha']
        ref=choices[key]
        assert sha(BASE/ref['src'])==ref['src_sha']
        prev=load(BASE/ref['src'])
        old=prev['target']
        raw=load(cache/(key+'.npz'))
        ms=[region(m,q['xy']) for m in raw['instances']]
        assert old.dtype==bool and old.any()
        scores=[overlap(old,m) for m in ms]
        record=dict(id=key,name=ref['name'],reference_px=int(old.sum()),click=q['xy'],
                    candidate_IoU=scores,exit_code=r['exit_code'])
        marker=root/'measurements'/key
        picked=(marker/'selection.json').is_file()
        result=root/'inputs'/key
        assert (result/'identity.json').is_file()==(r['exit_code']==0)
        x=35+i%3*404
        y=184+i//3*488
        label(x,y,NAMES[ref['name']],sz=23,bold=True)
        ix,iy=q['xy']
        ys,xs=np.where(old)
        left=xs.min();right=xs.max();top=ys.min();bottom=ys.max()
        cur=prev['photo'].copy()
        def draw_mask(m,rgb,w):
            contours=cv2.findContours(m.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
            assert contours
            cv2.drawContours(cur,contours,-1,rgb,w,cv2.LINE_AA)
        draw_mask(old,(23,47,50),6)
        draw_mask(old,(80,251,255),4)
        if picked:
            pick=read(marker/'selection.json')
            target=picture(marker/'target.png')[...,0]>127
            assert np.array_equal(target,ms[pick['candidate']])
            record.update(candidate=pick['candidate'],measured_px=int(target.sum()),
                            selected_IoU=overlap(old,target),miss=int((old&~target).sum()),excess=int((target&~old).sum()))
            draw_mask(target,(255,124,24),2)
            yy,xx=np.where(old|target)
            left=xx.min();right=xx.max();top=yy.min();bottom=yy.max()
            if not r['exit_code']:
                mesh=load(result/'scene.npz')
                record.update(mesh_IoU=overlap(old,mesh['target']),apparent_width_ratio=float(mesh['W']/prev['W']),
                    fitted_plate_normal_deg=float(np.degrees(np.arccos(np.clip(mesh['plate'][:3,2]@prev['plate'][:3,2],-1.,1.)))))
        cv2.circle(cur,(ix,iy),4,(16,40,49),-1,cv2.LINE_AA)
        cv2.circle(cur,(ix,iy),3,(255,255,255),-1,cv2.LINE_AA)
        # 4:3 crop with identical mapping for both outlines.
        unit=min(160,max(36,int(np.ceil(max((right-left+32)/4,(bottom-top+32)/3)))))
        a=int(np.clip((left+right-4*unit)//2,0,640-4*unit))
        b=int(np.clip((top+bottom-3*unit)//2,0,480-3*unit))
        tile=Image.fromarray(cur[b:b+3*unit,a:a+4*unit]).resize((382,287),Image.Resampling.LANCZOS)
        canvas.paste(tile,(x,y+42))
        if picked:
            label(x,y+350,'选区交并比 %.3f    漏掉 %d px    多选 %d px'%(record['selected_IoU'],record['miss'],record['excess']),sz=16)
        else:
            label(x,y+350,'未得到可用单件选区',sz=17)
        if r['exit_code']:
            label(x,y+388,'场景未建立，失败已保留','#924419',18,True)
        else:
            label(x,y+388,'可建模    网格投影交并比 %.3f'%record['mesh_IoU'],'#046952',18,True)
        report.append(record)
        print(key,r['exit_code'],record['selected_IoU'] if picked else 'rejected',scores)
    draw.line((35,1154,1230,1154),fill='#c7d3d0',width=2)
    label(35,1182,'交并比衡量与旧选区有多少重合。旧选区有标注误差，不能当作精确真值。可建模也不代表可夹取或视频自然。',sz=19)
    save(root/'overlap.json',dict(rows=report,kind='development, single click simulated from a prior mask; not semantic ground truth'))
    assert not (root/'overlap.png').exists()
    canvas.save(root/'overlap.png')
    canvas.resize((675,666),Image.Resampling.LANCZOS).save(root/'overlap.jpg',quality=92)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    collect(sys.argv[1],OUT/sys.argv[2])
