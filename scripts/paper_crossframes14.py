"""Common temporal readout for the earlier 65-frame and the 124-frame H3 outputs."""
import numpy as np
import cv2

NAMES={'p14z':'wan22','p14h':'h3ref','p14i':'h3fl'}
LENGTH={'ltx':65,'vace':65,'wan22':65,'h3ref':124,'h3fl':124}
SIZE={'ltx':(576,768),'vace':(480,640),'wan22':(480,640),'h3ref':(768,1024),'h3fl':(768,1024)}
def read_indices(model):
    return np.rint(np.linspace(0,LENGTH[model]-1,65)).astype(np.int64)

def frames(path,model):
    v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    n=LENGTH[model]
    assert v.isOpened() and v.get(cv2.CAP_PROP_FPS)==24 and v.get(cv2.CAP_PROP_FRAME_COUNT)==n,path
    a=np.empty((65,480,640,3),dtype=np.uint8)
    samples=read_indices(model)
    dst=0
    for t in range(n):
        ok,img=v.read()
        assert ok and img.shape==(*SIZE[model],3),(path,t)
        if samples[dst]==t:
            a[dst]=cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA)[...,::-1]
            dst+=1
    assert dst==65 and not v.read()[0]
    v.release()
    return a

def tasks(rows,g):
    items=[q for q in rows if q['model']=='vace' and q['seed']==11 and q['arm'] in ('image','full','locate','locate3d')]
    assert len(items)==26
    if g=='p14i':
        items=[q for q in items if not q['control']]
        assert len(items)==13
    return {(q['key'],q['arm']):q for q in items}
