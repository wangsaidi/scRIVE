"""Original AD61 primitives using the pinned observation tables and the AD11 colour key."""
from source import *
from verify import (aa, ad, M, B, C, bn, codes, genes, names, n, N, mark, cc, pos,
                    ranks, units, pts, atlas, stat, added, ds, classid)
import matplotlib, fitz
sys.path.insert(0,str(root/'GR_Figure2_choices'))
from style import (Plate, plt, wash, Polygon, Rectangle, P,
                   require_matplotlib_panel_alignment)
ink,mid,navy,sky,grey=[colors[k] for k in ['ink','mid','label','blue','grey']]
shared,teal,bg,pale,line,baseblue=[colors[k] for k in ['teal','forest','backing','empty','guide','band']]
mcol=[sky,grey]
rule=(0,(2.6,1.8))
cls=list(dict.fromkeys(classid))
assert len(cls)==6
hue=[colors[['teal','purple','blue','orange','magenta','olive'][cls.index(s)]] for s in classid]
def keydot(p,x,y,fc,label,ec='none',mark='o',sz=4.1):
    p.dot(x,y,fc,sz,mark,ec,.65)
    p.text(x+2.25,y,label,6.7,col=ink,ha='left')
def width_by(n,margin=3.1,gutter=4.4):
    w=(163-2*margin-gutter*(n-1))/n
    return [(margin+i*(w+gutter),w) for i in range(n)]


def band(p,x,y,w,caption,rhs='',size=7.55):
    p.text(x,y,caption,size,True,ha='left')
    if rhs:p.text(x+w,y,rhs,6.65,col=mid,ha='right')
    p.rule(x,y+2.68,x+w,y+2.68,line,.5)
def square(ax,coords,pad=.045):
    bb=ax.get_position()
    aspect=bb.width*ax.figure.get_figwidth()/(bb.height*ax.figure.get_figheight())
    lo,hi=coords.min(0),coords.max(0)
    ctr=(lo+hi)/2;hw=max(hi[0]-lo[0],aspect*(hi[1]-lo[1]))*(.5+pad)
    ax.set(xlim=(ctr[0]-hw,ctr[0]+hw),ylim=(ctr[1]-hw/aspect,ctr[1]+hw/aspect),aspect='equal')
    return np.array([hw,hw/aspect])
def maps(ax,u,layer,pal,radii,clip=None):
    xy=pts[u+'_xy']
    if clip is None:square(ax,xy)
    else:
        centre=(clip[0]+clip[1])/2
        square(ax,clip,0)
    for j,co in enumerate(pal):
        m=layer==j
        if m.any():ax.scatter(*xy[m].T,s=radii[j],c=co,lw=0,zorder=j+1,rasterized=True)
    assert sum(len(k.get_offsets()) for k in ax.collections)==len(layer)
def tiny(p,x,y,w,n,den,co,h=1.3):
    p.rule(x,y,x+w,y,pale,h*P)
    if n:p.rule(x,y,x+w*n/den,y,co,h*P)
def methodkey(p,y,x1,x2):
    keydot(p,x1,y,sky,'scRIVE',sz=4.5)
    keydot(p,x2,y,grey,'FacilityLocation',mark='D',sz=4.2)
def sig(j):return 0 if j<3 else 1
def indicator(p,x,y,j,sz=4.35):
    p.dot(x,y,mcol[sig(j)],sz,'D' if sig(j) else 'o')
def scatter(ax,t,idx,s=7):
    q=t.loc[t.early]
    ax.scatter(q.x,q.y,s=s,c=mcol[sig(idx)],marker='D' if sig(idx) else 'o',ec='white',lw=.24,zorder=6)
def context(p,x,y,w,h,detail=0):
    xy=pts['C11_xy'];ax=p.ax(x,y,w,h,group='overview' if not detail else 'window')
    if detail:
        idx=[0,1,2,3] if detail==1 else [4,5]
        limits=pd.concat([cc[i] for i in idx])[['x','y']].to_numpy()
        half=square(ax,limits,.07)
        xx=limits.min(0)/2+limits.max(0)/2
    else:
        idx=list(range(6));square(ax,xy,.023)
    ax.scatter(*xy.T,s=1.12 if detail else .38,c=bg,lw=0,rasterized=True)
    for j in idx:scatter(ax,cc[j],j,8.8 if detail else 5.2)
    if detail:return xx-half,half
    return ax
def plane(p,j,gi,x,y,w,h,tilt,deep,stroke=True):
    gene=['VWF',mark[j]][gi]
    t=cc[j];arr=t[['x','y']].to_numpy()
    # Both members of each pair use the same native extents and affine transform.
    u,v=((arr-arr.min(0))/(arr.max(0)-arr.min(0))).T
    def affine(a,b):return .068+.864*((1-tilt)*a+tilt*b), .095+.81*((1-.42*tilt)*b+.42*tilt*(1-a))
    X,Y=affine(u,v)
    ax=p.ax(x,y,w,h,group=('gene',gi))
    ax.set(xlim=(0,1),ylim=(0,1))
    if stroke:ax.add_patch(Polygon([affine(*pt) for pt in [(0,0),(1,0),(1,1),(0,1)]],fc=colors['plane'],ec=colors['outline'],lw=.58))
    hit=(t.early & t[gene].gt(0)).to_numpy()
    sel=t.early.to_numpy()
    assert sum(hit)==pos[j,genes.index(gene)]
    bgmask=~sel if deep else ~hit
    ax.scatter(X[bgmask],Y[bgmask],s=5.8,c=colors['points'],lw=0,zorder=2)
    if deep:
        neg=sel&~hit
        ax.scatter(X[neg],Y[neg],s=7.3,fc='white',ec=mid,lw=.48,zorder=3)
    ax.scatter(X[hit],Y[hit],s=9.3 if not sig(j) else 8.66,marker='o' if not sig(j) else 'D',c=mcol[sig(j)],ec='white',lw=.24,zorder=4)
    assert sum(len(q.get_offsets()) for q in ax.collections)==len(t)

class OriginalPage(Plate):
    def text(self,x,y,s,size=7.1,bold=False,col=ink,ha='center',**kw):
        if col==sky:col=navy
        return super().text(x,y,s,size,bold,col,ha,**kw)
