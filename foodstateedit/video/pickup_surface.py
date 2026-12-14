"""Regularize prediction residuals on visible food tracks, not on static screen pixels."""
import torch
import torch.nn.functional as F


def tridiagonal(data,valid,dc,velocity):
    # For each photo point solve (I + dc H + velocity D^T E D) u = H r.
    # H is the visibility diagonal. E links successive visible observations only.
    link=valid[:-1]&valid[1:]
    w=velocity*link.float()
    b=data*valid[:,:,None]
    ab=w[:,:,None]
    d=1.+dc*valid.float()
    d[1:]+=w
    d[:-1]+=w
    diagonal=d.clone()
    rhs=b.clone()
    n=len(valid)
    for t in range(1,n):
        q=w[t-1]/d[t-1]
        d[t]-=q*w[t-1]
        b[t]+=q[:,None]*b[t-1]
    u=torch.empty_like(b)
    u[-1]=b[-1]/d[-1,:,None]
    for t in range(n-2,-1,-1):
        u[t]=(b[t]+ab[t]*u[t+1])/d[t,:,None]
    residual=diagonal[:,:,None]*u-rhs
    residual[1:]-=ab*u[:-1]
    residual[:-1]-=ab*u[1:]
    assert (d>0).all() and residual.abs().max()<6.e-6 and not torch.any(u[~valid])
    return u,link,float(residual.abs().max())


def transport_prediction(x,rgb,track):
    n,h,w=x.shape[1:]
    uv=track['grid']
    m=track['valid']
    indices=track['indices']
    pixels=track['pixels']
    weights=track['weights']
    assert x.shape==rgb.shape==(3,n,480,640) and n in (33,65)
    assert uv.shape==(*m.shape,2) and m.shape[0]==n and m.shape[1]>100
    assert m.dtype==torch.bool and uv.dtype==weights.dtype==x.dtype==rgb.dtype==torch.float32
    assert indices.dtype==pixels.dtype==torch.int64 and indices.shape==weights.shape==(len(pixels),4)
    assert x.device==rgb.device and all(v.device==x.device for v in track.values())
    e=F.grid_sample((x-rgb).permute(1,0,2,3),uv[:,None],mode='bilinear',align_corners=False)
    e=e[:,:,0].transpose(1,2).contiguous()
    assert e.shape==(*m.shape,3)
    # The first pixel frame is given by the input photograph.
    e[0]=0
    u,link,eq=tridiagonal(e,m,.80,1.1*((n-1)/32.)**2)
    corr=(u-e).reshape(-1,3)
    add=(corr[indices]*weights[:,:,None]).sum(1)
    out=x.contiguous().clone()
    prior=out.view(3,-1)[:,pixels]
    adjusted=(prior+add.T).clamp(-1,1)
    out.view(3,-1)[:,pixels]=adjusted
    diff=(adjusted-prior).abs()
    assert pixels[0]>=w*h and torch.equal(out[:,0],x[:,0])
    assert torch.isfinite(diff).all() and diff.mean()>0 and link.any(1).all()
    rate=lambda z:float((z[1:]-z[:-1])[link].abs().mean())
    return out,dict(surface_pairs=int(link.sum()),updated_rgb_pixels=int((diff.sum(0)>0).sum()),
                    solve_max_error=eq,rgb_surface_l1=float(diff.mean()),
                    proposed_track_step=rate(u),initial_track_step=rate(e))
