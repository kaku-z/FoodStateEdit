"""Articulated pinch contacts and a short-tined spoon/fork hybrid."""
import numpy as np
from .geometry import sweep,merge,spoon_mesh,ChopsticksSpec,METAL,WOOD

def pinch_mesh(kind,opening,closed_gap,scale=1.,jaw_half_height=.017):
    """One stationary jaw/stick; the other rotates about a fixed back pivot.

    opening/closed_gap are *inner* clearances in plate-width units.
    """
    spec=ChopsticksSpec();radius=spec.tip_radius if kind=='chopsticks' else .004
    lower=-closed_gap/2-radius
    ys=[lower,lower+opening+2*radius];parts=[];s=np.linspace(0,1,12)
    for i,y in enumerate(ys):
        L=spec.length if kind=='chopsticks' else .68
        back=np.array([-L,(-1 if i==0 else 1)*(.03 if kind=='chopsticks' else .01),.02*i])
        tip=np.array([0,y,0.])
        path=tip[None]*(1-s[:,None])+back[None]*s[:,None]
        if kind=='chopsticks':
            r=spec.tip_radius+(spec.back_radius-spec.tip_radius)*s
            parts.append(sweep(path,r,r,sides=10,round_section=True,color=WOOD))
        else:
            # Thin gripping faces, broad in x/z, joined at a common rear hinge.
            hw=.004+.006*s;hh=(jaw_half_height-.004)*np.exp(-(s/.17)**4)+.004
            parts.append(sweep(path,hw,hh,color=METAL))
    result=merge(*parts);result['vertices']*=scale
    return result

def spork_mesh(scale=1.):
    base=spoon_mesh()
    centres=base['vertices'][base['faces']].mean(1)
    base['faces']=base['faces'][centres[:,0]<.074]
    prongs=[]
    for y in np.linspace(-.043,.043,4):
        s=np.linspace(0,1,7)
        path=np.c_[.062+.079*s,np.full(len(s),y),.022+.012*s]
        prongs.append(sweep(path,.009*(1-.4*s),.0035,color=METAL))
    result=merge(base,*prongs);result['vertices']*=scale
    return result
