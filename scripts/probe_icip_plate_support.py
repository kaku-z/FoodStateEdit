"""Compare local inpainting and plate-only donors on the fixed development footprints."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def polygon(shape,vertices):
    h,w=shape
    points=np.rint(np.asarray(vertices)*[w,h]-.5).astype(np.int32)
    mask=np.zeros(shape,np.uint8)
    cv2.fillPoly(mask,[points],1)
    assert mask.sum()>40
    return mask.astype(bool)


def plate_support_rgb(rgb,target,donors,blend=False):
    assert rgb.shape==(*target.shape,3) and target.shape==donors.shape and rgb.dtype==np.uint8
    assert target.any() and donors.sum()>=50 and not (target&donors).any()
    sy,sx=np.nonzero(donors)
    ty,tx=np.nonzero(target)
    scale=np.sqrt(donors.sum())
    center_x,center_y=tx.mean(),ty.mean()
    x=(sx-center_x)/scale
    y=(sy-center_y)/scale
    X=np.column_stack((np.ones(len(sx)),x,y))
    samples=rgb[sy,sx].astype(np.float64)
    local=1/(1+x*x+y*y)
    weights=local
    for _ in range(4):
        a=np.sqrt(weights)[:,None]
        B,_,rank,_=np.linalg.lstsq(X*a,samples*a,rcond=None)
        assert rank==3 and np.isfinite(B).all()
        residual=np.linalg.norm(X@B-samples,axis=1)
        scale_r=np.median(residual)+1
        weights=local/np.maximum(1,residual/(2.5*scale_r))
    Q=np.column_stack((np.ones(len(tx)),(tx-center_x)/scale,(ty-center_y)/scale))
    lo,hi=np.quantile(samples,(.02,.98),axis=0)
    predicted=np.clip(Q@B,lo,hi)
    if blend:
        # Match tone only to nearby boundary pixels consistent with visible plate color.
        # The plate fit acts as the unit-confidence prior away from the boundary.
        outer=(cv2.dilate(target.astype(np.uint8),np.ones((5,5),np.uint8))>0)&~target
        lab=cv2.cvtColor(rgb.astype(np.float32)/255.,cv2.COLOR_RGB2LAB)
        color=lab[donors][:,1:]
        median=np.median(color,axis=0)
        radius=float(np.quantile(np.linalg.norm(color-median,axis=1),.95))+4.
        plausible=np.linalg.norm(lab[:,:,1:]-median,axis=2)<=radius
        by,bx=np.nonzero(outer&plausible)
        assert len(by)>0,"no plate-like boundary evidence"
        q=np.column_stack((np.ones(len(bx)),(bx-center_x)/scale,(by-center_y)/scale))
        residual=np.clip(rgb[by,bx]-np.clip(q@B,lo,hi),-38,38)
        dist=(ty[:,None]-by)**2+(tx[:,None]-bx)**2
        near=np.exp(-dist/(2*4.**2))
        correction=(near@residual)/(1+near.sum(axis=1,keepdims=True))
        assert np.abs(correction).mean()>0 and np.isfinite(correction).all()
        predicted+=correction
        print("plate_boundary",len(by),"rgb_delta_l1",float(np.abs(correction).mean()),flush=True)
    predicted=np.rint(np.clip(predicted,0,255)).astype(np.uint8)
    out=rgb.copy()
    out[ty,tx]=predicted
    delta=np.abs(out.astype(np.float32)-rgb).mean(axis=-1)
    assert delta[target].mean()>0 and not delta[~target].any()
    return out,dict(mask_pixels=int(target.sum()),donor_pixels=int(donors.sum()),
                    source_delta_l1=float(delta[target].mean()),
                    donor_fit_median_rgb_l2=float(np.median(residual)))


def refine_whole_footprint(rgb,selected,donor):
    """Infer the uncertain edge band while protecting the annotated core."""
    n=int(selected.sum())
    limit=max(3,min(8,round(.22*np.sqrt(n))))
    seed_size=max(1,round(.1*np.sqrt(n)))
    def disk(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    seed=cv2.erode(selected.astype(np.uint8),disk(seed_size))>0
    band=cv2.dilate(selected.astype(np.uint8),disk(limit))>0
    assert seed.any() and not (seed&donor).any()
    marks=np.full(selected.shape,cv2.GC_BGD,np.uint8)
    marks[band]=cv2.GC_PR_BGD
    marks[selected]=cv2.GC_PR_FGD
    marks[seed]=cv2.GC_FGD
    marks[donor]=cv2.GC_BGD
    storage=np.zeros((1,65),np.float64)
    cv2.setRNGSeed(11)
    cv2.grabCut(rgb,marks,None,storage,storage.copy(),3,cv2.GC_INIT_WITH_MASK)
    proposal=np.isin(marks,(cv2.GC_FGD,cv2.GC_PR_FGD))
    _,labels=cv2.connectedComponents(proposal.astype(np.uint8))
    ids=np.unique(labels[seed])
    assert (ids>0).all()
    refined=np.isin(labels,ids)
    assert not (refined&~band).any() and not (refined&donor).any()
    return refined


def run(root,out,refine,blend):
    p=json.loads((root/"frozen"/"protocol.json").read_text(encoding="utf-8"))
    cases=p["cases"]
    out.mkdir()
    tile_w,tile_h=228,154
    strip=Image.new("RGB",(tile_w*4,tile_h*len(cases)),"#182a38")
    draw=ImageDraw.Draw(strip)
    results=[]
    for i,c in enumerate(cases):
        k=c["id"]
        rgb=np.asarray(Image.open(root/"frozen"/k/"first.png").convert("RGB"))
        h,w=rgb.shape[:2]
        selected=polygon((h,w),c["piece_polygon"])
        donor=polygon((h,w),c["support_polygon"])
        region=cv2.dilate(selected.astype(np.uint8),np.ones((3,3),np.uint8))>0
        donor&=~region
        original_fill=cv2.inpaint(rgb,region.astype(np.uint8),4.,cv2.INPAINT_TELEA)
        if refine:
            footprint=refine_whole_footprint(rgb,selected,donor)
            refined_support=cv2.dilate(footprint.astype(np.uint8),np.ones((3,3),np.uint8))>0
            support=refined_support&~donor
            assert support.any()
            delta=int(np.count_nonzero(support^region))
            print("edge_refinement",k,delta,flush=True)
        else:
            footprint=selected
            support=region
            delta=0
        isolated,receipt=plate_support_rgb(rgb,support,donor,blend)
        receipt["support_changed_pixels"]=delta
        if refine:
            Image.fromarray(footprint.astype(np.uint8)*255).save(out/f"{k}_footprint.png")
        Image.fromarray(isolated).save(out/f"{k}_support.png")
        border=Image.fromarray(rgb.copy())
        outline=np.rint(np.asarray(c["piece_polygon"])*[w,h]).astype(int).tolist()
        outline=list(map(tuple,outline))
        ImageDraw.Draw(border).line(outline+outline[:1],width=1,fill="#ffd266")
        ys,xs=np.nonzero(region|support)
        x0,x1=max(0,xs.min()-22),min(w,xs.max()+23)
        y0,y1=max(0,ys.min()-16),min(h,ys.max()+17)
        crop=(x0,y0,x1,y1)
        y=i*tile_h
        for j,(im,label) in enumerate(zip(
            (border,Image.fromarray(original_fill),Image.fromarray(isolated),
             Image.fromarray(np.where(support[:,:,None],0,rgb).astype(np.uint8))),
            (k,"Current Telea donor","Visible plate donors","Generated region in black"),strict=True)):
            chip=im.crop(crop).resize((tile_w,tile_h-22),Image.Resampling.LANCZOS)
            strip.paste(chip,(j*tile_w,y+22))
            draw.text((j*tile_w+5,y+4),label,fill="white")
        results.append(dict(case=k,**receipt))
    strip.save(out/"comparison.jpg",quality=94)
    with (out/"metrics.json").open("x",encoding="utf-8") as f:
        json.dump(results,f,indent=2)
    print("Rendered source-only dev previews:",len(results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--refine",action="store_true")
    parser.add_argument("--blend",action="store_true")
    a=parser.parse_args()
    run(a.root,a.out,a.refine,a.blend)

