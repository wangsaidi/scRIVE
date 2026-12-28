"""Source C11 t-SNE only. Three compartments, six labels and all 36 first ranks."""
from style import *
DC=[fcol[0],plum,shared]
order0=[1,3,5,2,4,0]
cats=['Epithelial','Immune','Vascular']
depts=[[1,3,5],[2,4],[0]]
labels0=['Arterial endothelium','Stem / TA-like / immature goblet','Mast cells','Immature goblet','Granulocytes','Stem / TA-like / immature goblet']
brief=['Arterial EC','Stem / TA-like','Mast cells','Immature goblet','Granulocytes','Tumor stem / TA-like']
sid=['cS01','cE02','cMA01','cE06','cM10','Tumor cE02']
gcol=lambda j:DC[[2,0,1,0,1,0][j]]
def bounds(j):
    # Matched windows centred on coordinate medians, clipped to the same atlas limits.
    midxy=np.clip(np.median(coords[matches[j]],0),-35,35)
    return np.array([midxy-5,midxy+5])
def map0(p,x,y,w,ix,group,focus=None,boxes=False):
    ax=p.ax(x,y,w,w,group=group)
    e=bounds(focus) if focus!=None else np.array([[-40,-40],[40,40]])
    ax.set(xlim=e[:,0],ylim=e[:,1])
    ok=((coords>=e[0])&(coords<e[1])).all(1)
    s0=(w/36)**1.36
    ax.scatter(*coords[ok].T,s=.37*s0 if focus==None else 1.78,c=fog,lw=0,rasterized=True)
    for j in ix:
        use=matches[j]&ok
        ax.scatter(*coords[use].T,c=gcol(j),s=(2.72 if j!=0 else 5.11)*s0 if focus==None else 3.74,
                   lw=0,rasterized=True,alpha=.86)
        if boxes:
            lo=bounds(j)[0]
            ax.add_patch(Rectangle(lo,10,10,fc='none',ec=mid,lw=.55))
    if focus!=None:p.box(x,y,w,w,'none',line,.51,5)
    return int((matches[ix].any(0)&ok).sum())
