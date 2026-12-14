"""Check point stability on the six known photos only. No candidate choice or old contour is supplied to the model."""
from observe_click_scene import SAM,Image,Path,np,json,torch,sha256,ready,build_sam3_image_model,Sam3Processor
import sys,os


@torch.inference_mode()
def run(spec,dest):
    ready()
    torch.set_num_threads(3)
    torch.manual_seed(11)
    src=Path('click_inputs')
    original=json.loads((src/'clicks.json').read_text())
    protocol=json.loads(spec.read_text())
    assert original==protocol['requests'] and len(protocol['coordinates'])==len(original)==6
    assert sha256(Path('observe_click_scene.py').read_bytes()).hexdigest()==protocol['sam_script']
    assert Path.cwd().resolve().is_relative_to(Path('/host/space0/guo-z/tf-ufi'))
    assert os.environ['HF_HUB_OFFLINE']=='1' and not dest.exists()
    dest.mkdir()
    sam=build_sam3_image_model(bpe_path=str(SAM/'assets/bpe_simple_vocab_16e6.txt.gz'),
        checkpoint_path=str(SAM/'sam3/sam3.pt'),load_from_HF=False,device='cuda',eval_mode=True,
        enable_segmentation=True,enable_inst_interactivity=True,compile=False)
    proc=Sam3Processor(sam,confidence_threshold=.30)
    results=[]
    for r,s in zip(original,protocol['coordinates'],strict=True):
        p=src/r['file']
        assert s['id']==p.stem and sha256(p.read_bytes()).hexdigest()==r['sha256']
        im=Image.open(p)
        assert im.mode=='RGB' and im.size==(640,480)
        points=np.asarray(s['xy'],np.float32)
        assert points.shape==(17,2) and (points[0]==r['xy']).all() and (points>=0).all() and (points<[640,480]).all()
        labels=np.ones(1,np.int32)
        outputs=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state=proc.set_image(im)
            for xy in points:
                hit,score,_=sam.predict_inst(state,point_coords=xy[None],point_labels=labels,
                                      multimask_output=True,return_logits=False,normalize_coords=True)
                assert hit.dtype==score.dtype==np.float32 and hit.shape==(3,480,640) and score.shape==(3,)
                assert np.isfinite(score).all() and ((hit==0.)|(hit==1.)).all() and hit.any()
                outputs.append((hit.astype(bool),score.copy()))
        masks,scores=map(np.stack,zip(*outputs,strict=True))
        prior=np.load('click_observations/'+s['id']+'.npz',allow_pickle=False)
        assert np.array_equal(prior['instances'],masks[0]) and np.array_equal(prior['scores'],scores[0]),'central click did not reproduce'
        result=dest/(s['id']+'.npz')
        with result.open('xb') as f:
            np.savez_compressed(f,clicks=points,instances=masks,scores=scores)
        item=dict(file=result.name,sha=sha256(result.read_bytes()).hexdigest(),central_exact=True,offset_requests=16,
                  pixel_variation=int(np.sum(masks[1:]!=masks[0])))
        print(item,flush=True)
        results.append(item)
    with (dest/'finished.json').open('x') as f:
        json.dump(dict(rows=results,protocol=sha256(spec.read_bytes()).hexdigest(),code=sha256(Path(__file__).read_bytes()).hexdigest()),f,indent=2)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    run(Path(sys.argv[1]),Path(sys.argv[2]))
