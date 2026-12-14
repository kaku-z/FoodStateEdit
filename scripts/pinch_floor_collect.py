"""Collect the three development cases, checking local food/tool adjacency in the actual label planes."""
from hashlib import sha256
from pinch_floor import np,OUT,save,read,sha,prepare,argparse,apply,centers,project,cv2
from pinch_floor_metrics import reference_paths,saved_states
from foodstateedit.utensils.swept_pinch import axes


def adjacency(d,states,labels):
    """Count shaft-labelled pixels with a 4-connected food neighbour near each contact.
    The radius is the same 16 pixels as for the two-sided tolerance. The tip
    assignment uses the nearer projected finite centreline of the two shafts.
    """
    assert labels.shape==(35,480,640) and labels.dtype==np.uint8
    assert np.array_equal(np.unique(labels),np.arange(3))
    c = centers(d,states[0])
    kernel = np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8)
    rows = []
    for (tool,P,M),lab in zip(states,labels,strict=True):
        rods = project(apply(P,axes(tool,d.W).reshape(4,3)*d.W),d.K).reshape(2,2,2)
        uv = project(apply(P,c),d.K)
        y,x = np.nonzero((lab==2)&(cv2.dilate((lab==1).astype(np.uint8),kernel)>0))
        xy = np.c_[x,y]+.5
        a = xy[:,None]-rods[None,:,0]
        b = rods[:,1]-rods[:,0]
        den = np.sum(b*b,axis=1)
        assert den.min()>1.
        h = np.clip((a*b).sum(2)/den,0.,1.)
        dist2 = ((a-h[:,:,None]*b)**2).sum(2)
        which = np.argmin(dist2,axis=1)
        nearby = np.sum((xy[:,None]-uv)**2,axis=2)<16.**2
        rows.append(np.sum(nearby&(which[:,None]==np.arange(2)),axis=0))
    a = np.array(rows)
    assert a.shape==(35,2)
    return dict(connected_pixels=a.tolist(),frames_per_side=(a>0).sum(0).tolist(),
                bilateral_frames=int((a.min(1)>0).sum()),minimum=a.min(0).tolist(),
                f45_f48=a[15:19].tolist(),f57=a[27].tolist())


def collect(a):
    folder,keys,x,d,_ = prepare(a.scene,a.tag,vars(a))
    assert a.summary.isidentifier()
    src = OUT/a.summary/folder.name
    params = read(src/'settings.json')['parameters']
    target = OUT/params['motion']/folder.name
    old = reference_paths(params['reference'],folder.name)
    compare = read(src/'summary.json')
    assert set(compare['scores'])==set(old)|{params['motion']}
    info = {}
    for code,folder_in in dict(old,**{params['motion']:target}).items():
        scores = compare['scores'][code]
        group = params['reference'] if code in old else 'approach'
        states = saved_states(folder_in,keys,group)
        with np.load(folder_in/'control.npz') as clip:
            assert np.array_equal(clip['xor'][0],x['photo'])
            labels = clip['labels']
            assert np.array_equal(labels[0],x['target'])
        assert scores['input_sha256']==keys
        assert scores['control_sha256']==sha(folder_in/'control.npz')
        assert scores['motion_sha256']==sha(folder_in/'motion.npz')
        assert scores['photo_sha256']==sha256(x['photo'].tobytes()).hexdigest()
        assert scores['target_sha256']==sha256(x['target'].tobytes()).hexdigest()
        assert scores['attached_frames']==list(range(30,65)) and scores['delta_l1']>0.
        actual = adjacency(d,states,labels[30:])
        m = scores['metrics']
        info[code] = dict(artifact=str(folder_in.relative_to(OUT.parent)).replace(chr(92),'/'),
            control_sha256=scores['control_sha256'],motion_sha256=scores['motion_sha256'],
            photo_sha256=scores['photo_sha256'],target_sha256=scores['target_sha256'],
            first_tool_frame=scores['first_tool_frame'],attached=scores['attached_frames'],
            delta_l1=scores['delta_l1'],peak_mg=scores['peak_mg'],radius_W=scores['radius_W'],
            min_photo=m['all']['min_photo_area'],min_width=m['all']['min_silhouette_width'],
            contact_positive=m['all']['bilateral_positive'],min_gap=m['all']['min_margin'],
            min_f45_f48=m['transition']['min_margin'],f57=scores['extra']['f57_margin'],
            min_f54_f64=m['terminal']['min_margin'],mean_line=scores['placement']['mean_line'],
            mean_midpoint=scores['placement']['mean_midpoint'],
            min_length=m['all']['weaker_min_length'],local_label_contact=actual)
        print(folder.name,code,'local label adjacency',actual['frames_per_side'],
              'min',actual['minimum'],'f57',actual['f57'],'bilateral',actual['bilateral_frames'])
    trial = read(target/'selected.json')['trial']
    if 'all_margin_px' in trial:
        current = compare['scores'][params['motion']]['metrics']
        assert trial['all_margin_px']==current['visible_contact']['clearance_px']
    save(folder/'receipt.json',dict(inputs=keys,summary_sha256=sha(src/'summary.json'),
                                   scores=info,changes=compare['changes']))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','pineapple','broccoli'))
    p.add_argument('tag')
    p.add_argument('summary')
    collect(p.parse_args())

