"""Label synchronized outputs. These presentation files never enter any measurement."""
from measure_pickup_transport import OUT, KEYS, video, Image, cv2, np, sys
from measure_pickup_sequence import control, ltx_result
from PIL import ImageDraw, ImageFont
from pathlib import Path
import subprocess

names=['叉取烤土豆','筷夹西兰花','勺取菠萝']
titles={'legacy':'原方案','transfer':'接触、遮挡和光影联合控制','old640':'旧控制 · 原图尺寸',
        'scale640':'新控制 · 原图尺寸','native640':'原图重建 · 12 fps','smooth24':'原图重建 · 24 fps',
        'reveal640':'原图重建 + 露出约束','reveal384':'接触控制 + 露出约束',
        'optical640':'右侧取食 · 原生去噪','optical_cone640':'右侧取食 · 限制偏色',
        'optical24':'右侧取食 · 24 fps','framed24':'腕部与取景联合规划','photo24':'取景规划 + 照片表面',
        'seated24':'连续接触与承托','photo_cone24':'照片表面 · 限制偏色','photo_surface24':'照片表面 · 跟踪去噪',
        'seated_cone24':'连续接触 · 限制偏色','seated_surface24':'连续接触 · 跟踪去噪',
        'glide24':'滑入、避让与连续刺入','glide_cone24':'连续运动 · 限制偏色','glide_surface24':'连续运动 · 跟踪去噪',
        'yield24':'受压变形与邻物避让','yield_cone24':'受压变形 · 限制偏色','yield_surface24':'受压变形 · 跟踪去噪',
        'radiant24':'受压变形与餐具反射','clear24':'受力平衡与邻物避让','clear_cone24':'平衡避让 · 限色','clear_surface24':'平衡避让 · 表面去噪',
        'legible24':'平衡避让与可见接触','legible_cone24':'接触可见 · 限色','legible_surface24':'接触可见 · 表面去噪',
        'arc24':'抬升、回撤与转腕','arc_cone24':'分段抬起 · 限色','arc_surface24':'分段抬起 · 表面去噪',
        'lift24':'分段抬升与转腕','lift_cone24':'分段抬升 · 限色','lift_surface24':'分段抬升 · 表面去噪',
        'roll24':'筷夹与转腕','roll_surface24':'筷夹转腕 · 表面去噪',
        'panel24':'反光与木纹','panel_surface24':'反光木纹 · 表面去噪',
        'balance24':'受力平衡与反射','balance_cone24':'受力平衡 · 限色','balance_surface24':'受力平衡 · 表面去噪',
        'radiant_cone24':'接触反射 · 限制偏色','radiant_surface24':'接触反射 · 跟踪去噪',
        'cone640':'原图重建 · 限制偏色','unit640':'原图重建 · 引导 1',
        'paced640':'右侧动作 · 12 fps','return640':'右侧回撤 · 12 fps'}


def font(n,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',n)


def pair_movie(path,arm1,arm2,seeds,cases,mode='vace'):
    assert not path.exists()
    if mode=='controls':
        assert seeds==[None]
        read_clip=lambda a,k,s: control(k,a)[0]
        heading='3D 动作控制预览 · 生成前'
    elif mode.startswith('ltx_'):
        roots=mode.split(',')
        assert seeds==[11] and len(roots) in (1,2) and all(d.startswith('ltx_') for d in roots)
        assert len(roots)==1 or arm1!=arm2
        runs={arm1:roots[0],arm2:roots[-1]}
        read_clip=lambda a,k,s: ltx_result(runs[a],a,k,s)
        heading='LTX-2.5'
    else:
        assert mode=='vace'
        read_clip=video
        heading='Wan2.1-VACE'
    preview=read_clip(arm2,KEYS[cases[0]],seeds[0])
    n,h,w,_=preview.shape
    fps=12*((n-1)//32)
    total=2*w+8
    out_h=h+88
    encoder=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-video_size',f'{total}x{out_h}','-framerate',str(fps),'-i','pipe:0','-an','-threads','4','-c:v','libx264',
        '-preset','fast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    for seed in seeds:
        for j in cases:
            key=KEYS[j]
            A=read_clip(arm1,key,seed)
            B=read_clip(arm2,key,seed)
            assert A.shape[1:]==B.shape[1:]==(h,w,3) and len(A)<=len(B)==n
            card=Image.new('RGB',(total,out_h),'#122622')
            draw=ImageDraw.Draw(card)
            for arm,x in [(arm1,14),(arm2,w+22)]:
                draw.text((x,10),titles[arm],font=font(19,True),fill='#e7f1eb' if arm==arm1 else '#a4eed7')
            subtitle=names[j] if mode=='controls' else names[j]+f'     /     种子 {seed}'
            draw.text((14,h+51),subtitle,font=font(16,True),fill='#eef8f4')
            draw.text((total-16,h+53),f'{heading}   ·   {w} × {h}   ·   dev',anchor='ra',font=font(14),fill='#bdd3c9')
            base=np.array(card)
            for i in range(n):
                canvas=base.copy()
                canvas[44:44+h,:w]=A[i*(len(A)-1)//(n-1)]
                canvas[44:44+h,w+8:]=B[i]
                canvas[-4:,:round(total*(i+1)/n)]=[102,218,173]
                encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
    reader=cv2.VideoCapture(str(path))
    assert reader.get(5)==fps
    count=0
    while reader.read()[0]:
        count+=1
    reader.release()
    assert count==len(cases)*len(seeds)*n
    print(path.name,count,'frames',fps,'fps',flush=True)


if __name__=='__main__':
    assert __debug__
    assert len(sys.argv) in (4,5)
    mode=sys.argv[4] if len(sys.argv)==5 else 'vace'
    seeds=[None] if mode=='controls' else ([11] if mode.startswith('ltx_') else [11,23])
    pair_movie(OUT/sys.argv[1],sys.argv[2],sys.argv[3],seeds,[0,1,2],mode)
