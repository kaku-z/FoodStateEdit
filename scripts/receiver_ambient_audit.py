"""Conditional calibration diagnostics, visibility ablations and paired control verification."""
from receiver_ambient_study import (np, npz, T, ROOT, Path, cv2, read, save, sha, tile, cases, observations,
                                    released_base, retrieve, archive, view, edt, Y, Image, png, sys)
from receiver_ambient_render import control, impact
from receiver_ambient import evidence, samples, directional_fit, features, shade
from PIL import ImageDraw, ImageFont


def cross_wedges(cam,data,field):
    """Leave each angular wedge out of the log-exposure regression. Keep geometry and tone fixed."""
    use,t,w = samples(cam,data)
    m = cam['target']
    cy,cx = np.argwhere(m).mean(0)
    y,x = np.nonzero(use)
    azimuth = np.arctan2(y-cy,x-cx)%(2.*np.pi)
    fold = np.floor(8.*azimuth/(2.*np.pi)).astype(int)
    assert set(np.unique(fold))==set(range(8))
    X = features(field[use])
    predicted = np.empty_like(t)
    uniform = np.empty_like(t)
    checks = []
    total = np.zeros(t.shape,np.uint8)
    for i in range(8):
        train,test = fold!=i,fold==i
        assert train.sum()>50 and test.sum()>10 and w[train].sum()>0. and w[test].sum()>0.
        z = directional_fit(X[train],t[train],w[train])[0]
        # Same Huber iterations and prior on the intercept as in the full fit.
        base = w[train]
        mass = base.copy()
        for _ in range(6):
            value = float(np.dot(mass,t[train])/(mass.sum()+.1*base.sum()))
            mass = base/np.maximum(1.,abs(t[train]-value)/.18)
        uniform[test] = value
        predicted[test] = X[test]@z
        total[test] += 1
        checks.append(dict(index=i,samples=int(test.sum()),weight=float(w[test].sum()),
                      constant=float(np.average(abs(t[test]-value),weights=w[test])),
                      directional=float(np.average(abs(t[test]-predicted[test]),weights=w[test]))))
    assert np.all(total==1) and np.isfinite(predicted).all() and np.isfinite(uniform).all()
    return dict(wedges=checks,conditional_on='fixed monocular depth, support tone, sample masks and weights',
            weight=float(w.sum()),samples=len(t),unfitted_tone=float(np.average(abs(t),weights=w)),
            constant=float(np.average(abs(t-uniform),weights=w)),
            directional=float(np.average(abs(t-predicted),weights=w)))


def compare_model(row,study,folder):
    key = row['key']
    report = read(study/'summary.json')['cases'][key]
    path = study/(key+'.npz')
    assert sha(path)==report['archive']
    maps = npz(path)
    cam,bed,_ = retrieve(row)
    obs = observations(cam,cam,cam['plate_donors'])
    data = evidence(cam,cam,obs)
    m,V = cam['target'],maps['field']
    assert np.array_equal(m,maps['target']) and V.shape==(480,640,3)
    assert np.array_equal(V[...,0],maps['visibility'])
    assert not data['height'][m].any() and not data['light'][m].any()
    folds = cross_wedges(cam,data,V)
    candidate = maps['clean']
    assert not np.any(candidate[~m]!=cam['clean'][~m])
    assert report['params']['reliability']['write_delta_l1']==float(abs(candidate[m]-bed['clean'][m]).mean())
    rows = {}
    panels = []
    # Replace only angular inputs under the missing instance. All observed inputs, contact and texture
    # samples, camera and photometric fit stay unchanged. The ablation never enters a control archive.
    for mode,neutral in (('mean', V[m].mean(0)), ('open', np.array([1.,0.,0.]))):
        angular = V.copy()
        angular[m] = neutral
        assert np.array_equal(angular[~m],V[~m])
        out,raw,_,fit,*_ = shade(cam,obs,data,angular,bed['clean'])
        assert fit['coefficients']==report['params']['fit']['coefficients']
        assert np.array_equal(out[~m],candidate[~m])
        effect = abs(candidate[m]-out[m])
        energy = float(effect.mean())
        gain = report['params']['reliability']['information_gain']
        assert np.isfinite(effect).all() and (energy>0.)==(gain>0.)
        rows[mode] = dict(replacement=neutral.tolist(),raw_l1=float(abs(raw[m]-maps['raw'][m]).mean()),
                          final_l1=energy,final_p95=float(np.quantile(effect,.95)),changed=int((effect.max(1)>0).sum()))
        panels.append(released_base(cam,out))
    seen = released_base(cam,bed['clean'])
    final = released_base(cam,candidate)
    raw = np.where(m[...,None],maps['raw'],seen)
    crop = tile([seen,view(V[...,0]),raw,panels[-1],final],m,
          ['先前底图','半球可见度','仅照明预测','去除区内遮挡项','完整方案'],folder/(key+'.png'),zoom=2)
    assert crop==report['crop']
    core = edt(m)>=6.
    quant = lambda im: np.quantile(im[core]@Y,[.05,.50,.95]).tolist()
    rim = (edt(~m)>0.) & (edt(~m)<=2.)
    source = abs(seen[rim]-data['light'][rim])
    result = dict(input=report['archive'],raw=rows,calibration=folds,core_Y_p05_p50_p95={
                    'bed':quant(seen),'forecast':quant(raw),'open':quant(panels[-1]),'ambient':quant(final)},
                  rim=dict(exterior=int(rim.sum()),reconstructed=int(cam['region'][rim].sum()),
                           fixed_l1=float(source.mean()),fixed_p95=float(np.quantile(source,.95))))
    print(key,'wedge MAE',round(folds['constant'],4),round(folds['directional'],4),'open vs full',
          round(rows['open']['final_l1'],5),'mean vs full',round(rows['mean']['final_l1'],5),flush=True)
    return result


def fixed_edges(old,new,m,aperture):
    """Measure the already fixed photometric discontinuity immediately outside the footprint."""
    values=[]
    for direction in range(4):
        shape=np.rot90(m,direction)
        region=np.rot90(aperture,direction)
        a=np.rot90(old@Y,direction)
        b=np.rot90(new@Y,direction)
        sel=~shape[:,:-3] & ~shape[:,1:-2] & shape[:,2:-1] & shape[:,3:]
        fixed=abs(a[:,:-3]-a[:,1:-2])[sel]
        assert np.array_equal(fixed,abs(b[:,:-3]-b[:,1:-2])[sel])
        step=(~region[:,:-3] & region[:,1:-2])[sel]
        before=abs(a[:,1:-2]-a[:,2:-1])[sel]
        after=abs(b[:,1:-2]-b[:,2:-1])[sel]
        values.append(np.c_[fixed,step,before,after])
    fixed,step,before,after=np.vstack(values).T
    assert len(fixed)>20
    strip=step>0.
    return dict(runs=len(fixed),fixed_jump_mean=float(fixed.mean()),fixed_jump_p90=float(np.quantile(fixed,.90)),
                reconstruction_entries=int(strip.sum()),reconstruction_total_jump=float(fixed[strip].sum()),
                reconstruction_over_20=int(np.sum(fixed[strip]>20.)),
                prior_crossing=float(before.mean()),current_crossing=float(after.mean()))


def timeline(bed,clip,xywh,out):
    """One native pixel per output pixel in both rows."""
    x,y,w,h=xywh
    frames=(30,34,36,40,44,52,64)
    left,top,gap=110,37,6
    sheet=Image.new('RGB',(left+len(frames)*(w+gap),top+2*(h+gap)),'#f5f5ef')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    for i,name in enumerate(('先前控制','环境遮挡')):
        draw.text((12,top+i*(h+gap)+6),name,font=font,fill='#203f46')
    for j,t in enumerate(frames):
        pos=left+j*(w+gap)
        draw.text((pos,6),'f%d'%t,font=font,fill='#203f46')
        for i,raw in enumerate((bed,clip)):
            crop=raw[t,y:y+h,x:x+w]
            assert crop.shape==(h,w,3)
            sheet.paste(Image.fromarray(crop),(pos,top+i*(h+gap)))
    png(out,np.asarray(sheet))


def paired(row,source,folder):
    key = row['key']
    cam,_,_ = retrieve(row)
    m,photo = cam['target'],cam['high']
    clip,labels,info = control(source/key,photo,m)
    ray,rl,rmeta = control(T/'ray1'/key,photo,m)
    bed,bl,bmeta = control(T/'bed_shift1'/key,photo,m)
    assert np.array_equal(labels,rl) and np.array_equal(labels,bl)
    assert info['prior_sha256']==rmeta['control_sha256'] and info['bed_sha256']==bmeta['control_sha256']
    assert impact(clip,ray,m,labels)==info['vs_ray'] and impact(clip,bed,m,labels)==info['vs_bed']
    assert np.array_equal(clip[0],photo) and np.array_equal(clip[:31],bed[:31])
    assert info['relative_volume_error']==rmeta['relative_volume_error']<1.e-8
    assert info['request']==rmeta['request'] and info['motion_sha256']==sha(T/'ray1'/key/'motion.npz')
    assert [v['frame'] for v in info['rows']]==list(range(31,65))
    for v in info['rows']:
        i=v['frame']
        assert int((m & (labels[i]==0)).sum())==v['opened']
        assert int(np.any(clip[i]!=ray[i],axis=2).sum())==v['changed']
        assert int(np.any(clip[i]!=bed[i],axis=2).sum())==v['vs_bed_pixels']
        assert abs(clip[i].astype(np.int16)-ray[i]).mean()==v['rgb_delta_l1']
        assert v['changed']<=v['receiver_pixels']<=v['opened']
    assert np.all((labels[30:]==2).any((1,2))) and np.all((labels[30:]==1).any((1,2)))
    meta = read(T/info['study']/'summary.json')['cases'][key]
    assert info['static_sha256']==meta['archive'] and info['receiver']==meta['params']
    assert info['mean_delta_l1']==info['vs_ray']['mean_delta_l1']>0.
    assert sha(source/key/'control.npz')==read(source/'summary.json')['cases'][key]['control_sha256']
    score = dict(sha256=info['control_sha256'],ray=info['vs_ray'],bed=info['vs_bed'],
        matching_labels=65,matching_start=31,original_matches=True,tool='fork',
        measured_gain=info['receiver']['reliability']['information_gain'],
        f64_boundary=fixed_edges(bed[-1],clip[-1],m,cam['region']))
    timeline(bed,clip,meta['crop'],folder/(key+'_motion.png'))
    x,y,w,h=meta['crop']
    assert w==h
    frames=[]
    for index in (36,44,64):
        panels = [photo,bed[index],clip[index]]
        frames.append([a[y:y+h,x:x+w].copy() for a in panels])
    print(key,'source f64 L1',round(score['bed']['final_source_l1'],3),'exterior',
          score['bed']['exterior_changes'],'foreground',score['bed']['foreground_changes'],flush=True)
    return score,frames


def grid(frames,folder):
    gap,step,left,top=9,286,158,64
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    for j,index in enumerate((36,44,64)):
        sheet=Image.new('RGB',(left+3*(step+gap),top+len(frames)*(step+gap)),'#f5f5ef')
        draw=ImageDraw.Draw(sheet)
        for k,head in enumerate(('原照片','先前控制  f%d'%index,'环境遮挡  f%d'%index)):
            draw.text((left+k*(step+gap),19),head,font=font,fill='#203f46')
        for i,(key,panels) in enumerate(frames.items()):
            row=top+i*(step+gap)
            draw.text((12,row+8),key,font=small,fill='#203f46')
            for k,arr in enumerate(panels[j]):
                crop=Image.fromarray(arr).resize((step,step),Image.Resampling.LANCZOS)
                sheet.paste(crop,(left+k*(step+gap),row))
        png(folder/('f%d.png'%index),np.array(sheet))


if __name__=='__main__':
    assert __debug__ and cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
    stage,subject,tag=sys.argv[1:]
    assert stage in ('static','controls') and all(z.startswith('ambient') and z.replace('_','').isalnum() for z in (subject,tag))
    parent,folder=T/subject,T/tag
    record=archive(folder,[Path(__file__).name,'receiver_ambient.py','receiver_ambient_study.py','receiver_ambient_render.py'])
    stamp=sha(parent/'summary.json')
    if stage=='static':
        assert sha(ROOT/'scripts'/'receiver_ambient.py')==read(parent/'summary.json')['code']['receiver_ambient.py']
    rows,frames={},{}
    for row in cases():
        key=row['key']
        if stage=='static':
            rows[key]=compare_model(row,parent,folder)
        else:
            rows[key],frames[key]=paired(row,parent,folder)
        save(folder/(key+'.json'),rows[key])
    if stage=='controls':
        grid(frames,folder)
    assert len(rows)==6 and stamp==sha(parent/'summary.json')
    assert all(sha(ROOT/'scripts'/n)==h for n,h in record.items())
    save(folder/'summary.json',dict(stage=stage,source=subject,source_sha256=stamp,cases=rows,code=record))
