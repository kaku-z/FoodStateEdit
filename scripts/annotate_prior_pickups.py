"""Pre-existing public development photos from November, independent candidate pool excluded."""
from prepare_projected_pickup import ROOT,read,save,load,sha,picture,Image,cv2,np

DATA=ROOT/'outputs/state_transport_20261125/bundles'
DEST=ROOT/'outputs/pickup_transfer_20261213/other_photos'

# Plate polygons in the photographic source coordinates. Existing target masks
# and depth only. No previously generated endpoint, control or pose is used.
CASES=[
    ('sausage','spoon','dish_1558116001__spoon_carry',480.,[[451,38],[512,53],[547,109],[509,115],[475,101]]),
    ('roast','fork','foodseg_261__fork_pierce',650.,[[461,245],[494,249],[503,339],[462,342],[453,313]]),
    ('chicken','chopsticks','foodseg_518__chopsticks_pinch',259.,[[13,157],[37,163],[60,202],[69,219],[37,219],[13,200]])]


def main():
    DEST.mkdir()
    save(DEST/'sources.json',dict(cases=CASES,inputs='November demonstration photographs, prior target masks and monocular depth, manually selected plate polygons',role='additional development examples'))
    for name,kind,folder,width,poly in CASES:
        src=DATA/folder
        dst=DEST/'annotations'/name
        dst.mkdir(parents=True)
        view=picture(src/'source_before.png')
        target=picture(src/'selected_instance.png')[...,0]
        state=load(src/'source_state.npz')
        z=state['original_depth']
        y,x=z.shape
        h=x*3//4
        top=(y-h)//2
        assert top>=0 and 4*h==x*3 and z.shape==view.shape[:2]==target.shape
        plate=np.zeros_like(target)
        cv2.fillPoly(plate,[np.int32(poly)],255)
        assert target.sum()==target[top:top+h].sum() and not np.any(plate&target)
        resize=lambda a,m:cv2.resize(a[top:top+h],(640,480),interpolation=m)
        Image.fromarray(resize(view,cv2.INTER_LANCZOS4)).save(dst/'photo.png')
        Image.fromarray(resize(target,cv2.INTER_NEAREST_EXACT)).save(dst/'target.png')
        Image.fromarray(resize(plate,cv2.INTER_NEAREST_EXACT)).save(dst/'plate.png')
        K=np.diag([640/x,640/x,1.])@np.array([[1.,0.,0.],[0.,1.,-top],[0.,0.,1.]])@state['intrinsics']
        np.savez_compressed(dst/'camera.npz',depth=resize(z,cv2.INTER_LINEAR),K=K,plate_span_px=width*640/x)
        save(dst/'origin.json',dict(assets={v:sha(src/v) for v in ['source_before.png','selected_instance.png','source_state.npz']},
                  crop=[0,top,x,h],plate=poly,original_width=x,original_height=y))
        print(name,view.shape,K[0,0],np.count_nonzero(target),np.count_nonzero(plate),np.min(z),flush=True)

if __name__=='__main__':
    assert __debug__
    main()
