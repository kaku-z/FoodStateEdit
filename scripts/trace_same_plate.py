"""Display recorded controls only. Labels on moving faces are never fed back into LTX."""
from same_plate_readout import D,E,PLAN,LABELS,JOB,open_media,load,save,read,sha,Path,sys,np,cv2,Image
from foodstateedit.video.contour_render import raster_depth_normal
from foodstateedit.utensils.rolling_contact import solid_center
from scipy.spatial.transform import Rotation
import json

C=(24,174,153)
G=(244,147,66)
F=(120,128,183)


def faces(surface,M,K,label):
    # Same 2x sampling grid and nearest-exact label reduction as native_pickup.layer.
    K2=np.diag([2.,2.,1.])@K
    V=surface['vertices_source']@M[:3,:3].T+M[:3,3]
    top=surface['observed_faces']
    a,b=[raster_depth_normal(V,surface['faces'][q],K2,1280,960)[0] for q in (top,~top)]
    observed=cv2.resize(((a<=b)&np.isfinite(a)).astype(np.uint8),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    projected=cv2.resize(np.isfinite(np.minimum(a,b)).astype(np.uint8),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    assert np.any(label==1)
    return observed&(label==1),projected


def trace(name,dest):
    r=D/name
    z=load(r/'scene/scene.npz')
    obj=load(r/'scene/surface.npz')
    p=r/'motion'
    rec=read(p/'withdraw.json')
    summary=read(p/'complete.json')
    m=load(p/'motion.npz')
    ctrl=load(p/'control.npz')
    rgb=np.bitwise_xor.accumulate(ctrl['xor'],axis=0)
    assert sha(p/'control.npz')==summary['control_sha256']
    P=m['poses_camera']
    M=m['material_poses_camera']
    assert M.shape==P.shape==(65,4,4) and np.array_equal(m['load_attached'],np.arange(65)>=30)
    link=np.linalg.solve(P[30],M[30])
    residual=np.max(abs(P[30:]@link-M[30:]))
    assert residual<1.e-8 and np.max(abs(np.linalg.det(M[:,:3,:3])-1.))<1.e-8
    K=np.diag([5/3,5/3,1])@z['K']
    n=z['plate'][:3,2]
    center=M[:,:3,:3]@solid_center(obj)+M[:,:3,3]
    heights=(center-center[30])@n/z['W']
    coord=center@K.T
    uv=coord[:,:2]/coord[:,2:3]
    assert abs(heights[-1]-rec['height'])<1.e-8 and np.max(abs(uv[-1]-rec['goal']))<1.e-5
    spin=Rotation.from_matrix(M[30:,:3,:3]@np.linalg.inv(M[30,:3,:3])).magnitude()*180/np.pi
    assert abs(spin[-1]-rec['rotation_deg'])<1.e-7
    target=z['target']
    contours=cv2.findContours(target.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    assert len(contours)==1
    u=read(p/'engage.json')
    data=dict(id=name,xy=PLAN[name],pixels=int(target.sum()),approach=2*u['onset12'],depth=u['prong_depth_W'],
          vertices=len(obj['vertices_source']),triangles=len(obj['faces']),volume_error=summary['relative_volume_error'],
          centroid=uv.round(3).tolist(),projected_goal=rec['goal'],candidates=rec['feasible_hull'],
          residual=float(residual),visibility=rec['visibility'],angles=rec['offsets'],t=[])
    dest.mkdir()
    path=E/(name+'.mp4')
    assert sha(path)==read(JOB/'planned'/name/'11/complete.json')['raw_sha256']
    cap=open_media(path)
    for t,label in enumerate(ctrl['labels']):
        ok,raw=cap.read()
        assert ok and raw.shape==(576,768,3)
        raw=cv2.resize(raw,(640,480),interpolation=cv2.INTER_AREA)[...,::-1]
        foreground=label==1
        if t==0:
            # emit() writes the unmodified photograph and measured mask at f0 at 1x.
            assert np.array_equal(rgb[0],z['photo']) and np.array_equal(foreground,target)
            projected=np.isfinite(raster_depth_normal(obj['vertices_source'],obj['faces'][obj['observed_faces']],K,640,480)[0])
            assert np.array_equal(projected,target)
            top=target
        else:
            top,projected=faces(obj,M[t],K,label)
        assert not np.any(foreground&~projected),(name,t,int((foreground&~projected).sum()))
        tool=label==2
        extra=foreground&~top
        q=target&(label==0)
        y,x=np.where(foreground)
        record=dict(height=float(heights[t]),angle=float(spin[t-30]) if t>=30 else 0.,
                unrevealed=int(target.sum()-q.sum()),front=int(top.sum()),new=int(extra.sum()),size=[int(np.ptp(x)+1),int(np.ptp(y)+1)],
                center_delta=float(np.linalg.norm(uv[t]-uv[30])))
        data['t'].append(record)
        diag=np.rint(.28*z['photo']+.72*np.array([241,244,237])).astype('uint8')
        diag[q]=[147,202,236]
        diag[top]=C
        diag[extra]=G
        diag[tool]=F
        cv2.drawContours(diag,contours,-1,(63,84,88),1,cv2.LINE_AA)
        if t>=31:
            cv2.polylines(diag,[np.rint(uv[30:t+1]).astype('int32')],False,(28,67,67),2,cv2.LINE_AA)
        cv2.circle(diag,tuple(np.rint(uv[t]).astype('int32')),4,(255,250,190),-1,cv2.LINE_AA)
        panel=np.hstack((diag,rgb[t],raw))
        with (dest/f'{t}.jpg').open('xb') as stream:
            Image.fromarray(panel).save(stream,'JPEG',quality=92,subsampling=0)
    assert not cap.read()[0]
    cap.release()
    assert data['t'][0]['new']==0 and data['t'][-1]['unrevealed']==0
    print(name,'f30, f64',[(r['size'],r['front'],r['new']) for r in (data['t'][30],data['t'][-1])],flush=True)
    return data


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    out=E/sys.argv[1]
    assert out.parent==E and not out.exists()
    out.mkdir()
    cv2.setNumThreads(1)
    traces=[trace(name,out/name) for name in PLAN]
    save(out/'data.json',traces)
    with (out/'measures.js').open('x',encoding='utf8') as h:
        h.write('const cases='+json.dumps(traces,separators=(',',':'),allow_nan=False)+';')
