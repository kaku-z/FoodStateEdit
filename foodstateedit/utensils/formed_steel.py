"""Curved fork blank with four rounded, tapered prongs. Coordinates are plate widths."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from .geometry import mesh,merge,METAL,ForkSpec
from .contact_actions import smooth


def rounded_bar(X,Y,Z,half,thickness,crown):
    n=16
    phase=2*np.pi*np.arange(n)/n
    def shape(x,p):
        return np.sign(x)*np.abs(x)**p
    across=shape(np.cos(phase),.62)
    h=shape(np.sin(phase),.62)
    y=Y[:,None]+half[:,None]*across
    z=Z[:,None]+thickness[:,None]*h+crown[:,None]*(1-across**2)
    v=np.stack([np.broadcast_to(-X[:,None],y.shape),y,z],-1).reshape(-1,3)
    f=[]
    for i in range(len(X)-1):
        for k in range(n):
            a,b=i*n+k,i*n+(k+1)%n
            f.extend([[a,a+n,b+n],[a,b+n,b]])
    last=n*(len(X)-1)
    for j in range(1,n-1):
        f.extend([[0,j,j+1],[last,last+j+1,last+j]])
    return mesh(v,f,METAL)


def forged_fork(W,tips):
    S=ForkSpec()
    assert S.tines==4 and tips.shape==(4,3)
    assert np.max(abs(tips[:,[0,2]]))<1.e-7
    span=np.linspace(-S.tine_span/2,S.tine_span/2,S.tines)
    assert np.max(abs(tips[:,1]-span))<1.e-6
    profiles=np.array([[0,0],[.040,0],[.087,-.0045],[.118,-.0062],
        [.148,-.003],[.184,.0057],[.228,.011],[.30,.016],[.50,.035],[.71,.045],[.75,.044]])
    depth=PchipInterpolator(*profiles.T)
    parts=[]
    # Keep the contact-axis segment straight. Curvature starts behind the bite.
    x=np.array([0,.001,.003,.009,.022,.039,.057,.076,.09,.103,.11,.114,.118,.121])
    half=np.array([.0009,.0019,.0029,.0039,.0048,.0056,.0064,.007,.0074,.0079,.0082,.0086,.0097,.0114])
    thick=.00085+.0021*smooth(x/.025)
    for j,y in enumerate(span):
        outer=(j==0 or j==3)
        line=y*(1-.175*smooth((x-.038)/.081))
        width=half*(1+.12*outer)
        crown=-.0015*smooth(x/.045)
        dip=-.004*smooth((x-.04)/.079)*(1-(y/.0465)**2)
        parts.append(rounded_bar(x,line,depth(x)+dip,width,thick,crown))
    section=np.array([[.119,.0465,.0024],[.122,.0475,.0032],[.132,.047,.0034],
                      [.149,.040,.0034],[.164,.029,.0038],[.18,.018,.0042],
                      [.203,.0125,.0046],[.229,.0116,.0046],[.28,.0124,.0044],
                      [.39,.015,.0043],[.53,.019,.0041],[.667,.0224,.0042],
                      [.718,.0236,.0045],[.74,.0196,.0042],[.747,.012,.003],[.75,.002,.001]])
    x=np.unique(np.r_[section[:,0],np.linspace(.119,.23,16)])
    y=np.zeros_like(x)
    width=PchipInterpolator(section[:,0],section[:,1])(x)
    gauge=PchipInterpolator(section[:,0],section[:,2])(x)
    crown=-.15*width+(.148*width+.0019)*smooth((x-.151)/.055)
    crown+=.002*np.exp(-((x-.14)/.013)**2)
    parts.append(rounded_bar(x,y,depth(x),width,gauge,crown))
    m=merge(*parts)
    return steel_normals(m,W)


def steel_normals(m,W):
    v=m['vertices']*W
    F=m['faces']
    tri=v[F]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    assert np.min(np.linalg.norm(normals,axis=1))>1.e-13
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    total=np.zeros_like(v)
    # Angle-weighted normals are independent of which diagonal split the quad.
    for j in range(3):
        a=tri[:,(j+1)%3]-tri[:,j]
        b=tri[:,(j+2)%3]-tri[:,j]
        angle=np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),(a*b).sum(1))
        np.add.at(total,F[:,j],normals*angle[:,None])
    total/=np.linalg.norm(total,axis=1)[:,None]
    assert np.isfinite(total).all()
    m['vertices']=v
    return m,np.ascontiguousarray(total[F])
