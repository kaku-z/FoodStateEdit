"""Specular lighting in the moving tool frame. Only for construction of controls."""
import numpy as np
from .pickup_radiance import illumination,reflection,surface,perimeter,unit,smooth


def panels(cam,points,rays):
    # The visible table and room remain in the low-frequency field. Narrow
    # highlights outside the photograph are a prior, not recovered HDR data.
    L=perimeter(cam,points,rays)
    x,y,z=(rays@cam['axes']).T
    # Reflect a set of long light sources, dark mullions and an overhead camera.
    u=.48*x+.88*y+.22*z
    v=x-.16*z
    dark=np.exp(-((u+.42)/.135)**2)+.87*np.exp(-((v-.52)/.11)**2)
    dark+=.76*np.exp(-(x*x+y*y)/.042)
    sky=1.76*np.exp(-((u-.026)/.105)**2)+1.18*np.exp(-((u+.674)/.094)**2)
    sky+=.86*np.exp(-((v-.29)/.073)**2)
    weight=smooth((z+.07)/.42)
    rim=(.20+.46*L)*(1.-.95*np.minimum(dark,1.)[:,None])
    return L+weight[:,None]*(rim+sky[:,None]*np.array([.971,1.,1.027])-L)


def polished(cam,P,M,points,normals):
    eye=unit(-points)
    cosine=np.sum(eye*normals,axis=1)
    R=2.*cosine[:,None]*normals-eye
    tangent=unit(np.cross(R,P[:3,0]))
    across=np.cross(tangent,R)
    gloss=cam['finish_log']
    gloss['samples']+=len(points)
    if cam['kind']=='chopsticks':
        # Anisotropic surface variation moves with the lengthwise wood fibre.
        base=surface(cam,P,M,points,normals)
        local=(points-P[:3,3])@P[:3,:3]/cam['W']
        x,y,z=local.T
        phase=520.*(z-.02*np.clip(-x/.9,0.,1.)*(y>0))+8*x+np.sin(9.*x)
        gloss['wood']+=len(x)
        grain=.945+.047*np.sin(phase)+.033*np.sin(1.72*phase+.4)
        scatter=.72+.22*np.maximum(0.,normals@cam['incoming'])
        # Fibre aligned highlights are broad along the shaft.
        h=unit(cam['incoming']+eye)
        shine=(np.maximum(0.,np.sum(h*normals,1))**9
               *np.exp(-2.*(h@P[:3,0])**2))
        return base*(grain*scatter)[:,None]+.059*shine[:,None]*np.array([.97,1.,1.04])
    assert cam['kind'] in ('fork','spoon')
    gloss['steel']+=len(R)
    # Seven samples along the local anisotropy axes, deterministic between frames.
    light=.34*reflection(cam,M,points,R,panels)
    for offset,energy in ((tangent*.055,.15),(across*.032,.13),(tangent*.134,.05)):
        for sign in (-1.,1.):
            light+=energy*reflection(cam,M,points,unit(R+sign*offset),panels)
    f=.78+.204*(1.-abs(cosine))**5
    return 1.-np.exp(-cam['exposure']*1.33*(.011+light*f[:,None]))


def finish(cam,*,rgb=False):
    stats=illumination(cam,rgb=rgb)
    state=dict(samples=0,steel=0,wood=0)
    cam.update(shade_tool=polished,finish_log=state)
    return dict(stats,finish=state)
