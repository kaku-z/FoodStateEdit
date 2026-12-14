"""A fixed, unretouched plate test. Data are extracted from the decoded videos, not from the plan."""
from paper_crossmodel14 import *
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"]=42
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import matplotlib.colors as colors
NAMES2={'ltx':'LTX-2.5', 'vace':'Wan2.1-VACE-1.3B','wan22':'Wan2.2-VACE-Fun-A14B','h3ref':'MiniMax-H3 Ref2VA'}
INK='#122D3C'
MUTE='#445D6B'
ACC='#006B65'
DARK='#173B4C'
BG='#F1F5F6'
WS='#FFFFFF'
PINS=['#007973','#AF4B1F','#1C62AD']
POS=['Lower left','Upper','Lower right']
TEXT=['A','B','C']
def label(fig,x,y,t,size=9,bold=False,col=INK,ha="left",va="center"):
    fig.text(x,1-y,t,fontsize=size,ha=ha,va=va,fontweight='bold' if bold else 'normal',color=col,linespacing=1.26)
def picture(fig,x,y,w,h,a):
    axes=fig.add_axes([x,1-y-h,w,h]);axes.set_axis_off()
    axes.imshow(a,aspect='auto',interpolation='none')
    return axes
def site_matrix(rows,model,field,mode):
    out=[]
    for k in CHOICE:
        a,=[r for r in rows if r['key']==k and r['model']==model and r['mode']==mode]
        out.append([float(a[field+'_site'+str(j)]) for j in range(3)])
    return np.array(out)
def matrix(fig,x,y,w,h,z,lim,fs=8,show_y=True):
    cmap=LinearSegmentedColormap.from_list('value',['#F0F5F6','#B5DBD5','#37978F','#004942'])
    for col in range(3):
        label(fig,x+(col+.5)*w/3,y-.031,TEXT[col],fs,True,PINS[col],'center')
    for row in range(3):
        if show_y:
            label(fig,x-.008,y+(row+.5)*h/3,TEXT[row],fs,True,PINS[row],'right')
        for col in range(3):
            u=x+col*w/3;v=y+row*h/3
            r=z[row,col]
            best=r>max(np.delete(z[row],col))
            ax=Rectangle((u,1-v-h/3),w/3,h/3,fc=cmap(np.clip(r/lim,0,1)),ec=WS,linewidth=1,transform=fig.transFigure)
            fig.add_artist(ax)
            if row==col:
                fig.add_artist(Rectangle((u+.0017,1-v-h/3+.0034),w/3-.0034,h/3-.0068,fc='none',
                              ec='#F8C360' if r/lim>.54 else '#99732D',lw=.9,transform=fig.transFigure))
            label(fig,u+w/6,v+h/6,f'{r:.1f}',fs,best,WS if r/lim>.61 else INK,'center')
def get_all(folder):
    with (folder/'clips.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def page(folder,dest,model):
    rows=get_all(folder)
    h=6.75
    fig=plt.figure(figsize=(13,h),dpi=180,facecolor=WS)
    label(fig,.021,.052,'Change the requested bite. Does the fork follow?',19,True)
    label(fig,.978,.049,NAMES2[model]+'   /   SEED 11',10,True,ACC,'right')
    label(fig,.022,.11,'Same photograph, seed and sampling settings. Within each column, both inputs name the same target.',10,False,MUTE)
    label(fig,.022,.185,'Original photograph',11,True)
    W=.216;H=W*13/h*.75
    a=picture(fig,.022,.218,W,H,photos()['broccoli'])
    for i,(x,y) in enumerate(SITES['broccoli']):
        a.add_patch(Circle((x,y),23,fc='none',ec=WS,lw=3.0))
        a.add_patch(Circle((x,y),23,fc='none',ec=PINS[i],lw=1.7))
        x+= [-50,50,50][i]
        a.add_patch(Circle((x,y),25,fc=PINS[i],ec=WS,lw=1.2))
        a.text(x,y,TEXT[i],color=WS,ha='center',va='center',fontsize=9,fontweight='bold')
    label(fig,.022,.599,'Prompt fragment',10,True)
    label(fig,.022,.658,'“... pierces the [position] broccoli\nfloret and lifts it clear of the plate.”',9.2,False,MUTE)
    label(fig,.022,.758,'Rows and columns',10,True)
    label(fig,.022,.827,'Each grid row is a request.\nColumns identify the measured site.\nThe gold outline marks the target.',9.1,False,MUTE)
    matrix_x=.803
    label(fig,matrix_x,.173,'Change by site',10.6,True)
    for j,k in enumerate(CHOICE):
        x=.253+j*.172
        label(fig,x,.185,TEXT[j]+'   '+POS[j],10.8,True,PINS[j])
    index=read_indices(model)
    for i,mode in enumerate(['photo','planned']):
        y=.22+i*.353
        label(fig,.253,y+.015,['Photograph + location text','Same inputs + planned pickup'][i],9.8,True,INK if i==0 else ACC)
        z=site_matrix(rows,model,'d',mode)
        matrix(fig,matrix_x,y+.048,.178,.24,z,140,8.3)
        for j,k in enumerate(CHOICE):
            r,=[r for r in rows if r['key']==k and r['model']==model and r['mode']==mode]
            raw=ROOT/r['path']
            assert sha(raw)==r['sha256']
            frame=frames(raw,model)[60]
            picture(fig,.253+j*.172,y+.048,.167,.167*13/h*.75,frame)
        n=sum(z[j,j]>max(np.delete(z[j],j)) for j in range(3))
        label(fig,matrix_x,y+.315,'Target largest in '+str(n)+'/3 rows',8.9,True,ACC if i else MUTE)
    label(fig,.022,.952,'Decoded frame '+str(index[60])+' of '+str(LENGTH[model])+' (zero-based). Grids show mean absolute RGB change from the decoded first frame at the three sites, averaged over the final ten phase samples.',8.3,False,MUTE)
    label(fig,.022,.979,'Site change can include occlusion, camera motion or lighting. It does not establish the identity of the carried piece. One development photograph.',8.3,False,MUTE)
    fig.savefig(dest/(model+'.pdf'),metadata={'Title':NAMES2[model]+' · Same-plate location test'})
    fig.savefig(dest/(model+'.png'),dpi=190)
    plt.close(fig)
def table(folder,dest):
    rows=get_all(folder)
    fig=plt.figure(figsize=(10.8,5.8),dpi=200)
    for j,m in enumerate(NAMES2):
        x=.195+.204*j
        name=['LTX-2.5','Wan2.1-VACE 1.3B','Wan2.2-VACE A14B','H3 Ref2VA'][j]
        label(fig,x+.089,.049,name,11.65,True,INK,'center')
        for i,mode in enumerate(['photo','planned']):
            y=.129+.412*i
            z=site_matrix(rows,m,'d',mode)
            matrix(fig,x,y,.18,.358,z,140,10.25)
    label(fig,.004,.232,'Location text\nand photograph',11,True)
    label(fig,.004,.401,'A   Lower left\nB   Upper\nC   Lower right',10,False,MUTE)
    label(fig,.004,.65,'Same inputs\nplus 3D plan',11,True,ACC)
    label(fig,.004,.809,'Gold cells mark\nrequested sites.',10,False,MUTE)
    label(fig,.004,.968,'Rows = requested location. Columns = measured site. Darker cells indicate larger local RGB change. All combinations at seed 11.',10,False,MUTE)
    fig.savefig(dest/'transfer.pdf',metadata={'Title':'Location response by backend'})
    plt.close(fig)
if __name__=='__main__':
    cv2.setNumThreads(1)
    d=P/'cross'/sys.argv[1]; out=d/sys.argv[2];out.mkdir()
    for m in sys.argv[3:]:
        page(d,out,m)
    if sys.argv[3:]==list(NAMES2):
        table(d,out)
