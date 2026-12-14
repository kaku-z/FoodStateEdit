"""Vertical separation of two triangulated surfaces over a planar support polygon."""
import numpy as np
from numba import njit
from .natural_motion import apply
from .transfer_path import bowl_height


def boundary(food):
    tri=food['faces'][food['bottom_faces']]
    base=food['underside_source']
    assert np.array_equal(food['vertices_source'][len(base):],base)
    edges=np.vstack([tri[:,[i,(i+1)%3]] for i in range(3)])-len(base)
    idx,count=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    assert np.min(idx)==0 and np.max(idx)<len(base) and count.max()==2
    outline=idx[count==1]
    assert len(outline)>2 and np.max(np.bincount(outline.flatten()))==2
    return outline


@njit(cache=True)
def intersections(xy,outline,tool,faces):
    """Vertices of a triangle/footprint overlay. Z is linear within each triangle."""
    lo_x=xy[:,0].min()
    hi_x=xy[:,0].max()
    lo_y=xy[:,1].min()
    hi_y=xy[:,1].max()
    data=[(xy[i,0],xy[i,1],0.) for i in range(len(xy))]
    for x,y,z in tool:
        if not lo_x<=x<=hi_x or not lo_y<=y<=hi_y:
            continue
        inside=False
        for a,b in outline:
            ax,ay=xy[a];bx,by=xy[b]
            if (ay>y)!=(by>y) and x<ax+(y-ay)*(bx-ax)/(by-ay):
                inside=not inside
        if inside:
            data.append((x,y,z))
    for triangle in faces:
        i,j,k=triangle
        ax,ay,az=tool[i];bx,by,bz=tool[j];cx,cy,cz=tool[k]
        lx,hx=min(ax,bx,cx),max(ax,bx,cx)
        ly,hy=min(ay,by,cy),max(ay,by,cy)
        if lx>hi_x or hx<lo_x or ly>hi_y or hy<lo_y:
            continue
        A,B,C,D=bx-ax,cx-ax,by-ay,cy-ay
        det=A*D-B*C
        if abs(det)>1.e-16:
            for vi in range(len(xy)):
                x,y=xy[vi]
                if not lx<=x<=hx or not ly<=y<=hy:
                    continue
                u=(D*(x-ax)-B*(y-ay))/det
                v=(A*(y-ay)-C*(x-ax))/det
                if min(u,v,1-u-v)>=-1.e-9:
                    h=az+(bz-az)*u+(cz-az)*v
                    data[vi]=(x,y,max(h,data[vi][2]))
        for f in range(3):
            v,w=triangle[f],triangle[(f+1)%3]
            if v>w:
                # Both orientations are possible in a swept mesh. Count all edges.
                v,w=w,v
            x,y,z=tool[v]
            dx,dy,dz=tool[w]-tool[v]
            for a,b in outline:
                ux,uy=xy[a];vx,vy=xy[b]
                if max(ux,vx)<lx or min(ux,vx)>hx or max(uy,vy)<ly or min(uy,vy)>hy:
                    continue
                ex,ey=vx-ux,vy-uy
                det=dx*ey-dy*ex
                if abs(det)<1.e-15:
                    continue
                t=((ux-x)*ey-(uy-y)*ex)/det
                s=((ux-x)*dy-(uy-y)*dx)/det
                if 0<t<1 and 0<s<1:
                    data.append((x+t*dx,y+t*dy,z+t*dz))
    return np.array(data)


def shell_envelope(cam,B0,B,outline,R,P,utensil):
    W=cam['W']
    U=cam['axes']
    n=U[:,2]
    X=cam['food']['underside_source']-B0
    xy=X@R.T@U[:,:2]/W
    vertices=(apply(P,utensil['vertices'])-B)@U/W
    points=intersections(xy,outline,vertices,utensil['faces'])
    assert len(points)>=len(xy) and np.isfinite(points).all()
    return points


def envelope(cam,B0,B,outline,R,P,utensil):
    points=shell_envelope(cam,B0,B,outline,R,P,utensil)
    U,W=cam['axes'],cam['W']
    xy=points[:len(cam['food']['underside_source']),:2]
    # Include the analytic inner bowl in addition to the triangulated shell.
    analytic=bowl_height(P[:3,:3],P[:3,3],B+W*xy@U[:,:2].T,U[:,2],W)
    points[:len(xy),2]=np.maximum(points[:len(xy),2],analytic)
    return points
