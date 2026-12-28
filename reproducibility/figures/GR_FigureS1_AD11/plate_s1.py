"""Shared plotting primitives, adapted from GR_FigureS1_AD62/{style,a,d}.py."""
from source import check
check()
from verify import *
import sys, collections
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.colors import to_rgb
from printlayout import require_matplotlib_panel_alignment
P=72/25.4
ink='#151515'; mid='#38464F'; blue_text='#3170A5'; sky='#377EB9'
colors=['#974F9F',sky,'#4DAE48']
text_colors=['#843F8D','#285F8F','#2F7335']
grey='#65747D'; pale='#E2E8EC'; light='#F3F6F8'; line='#A6B6C1'; guide='#B9C3C8'
baseblue='#E2EDF6'; muted='#A8BAC4'; O='#B57736'
rule=(0,(2.6,1.8))
def wash(col,r):
    return tuple(1-r*(1-np.array(to_rgb(col))))
class Plate:
    def __init__(self,tag,no,height,title,sub):
        self.tag=tag
        self.id=f'{tag}{no:02}'
        self.h=height
        self.w=163
        self.fig=plt.figure(figsize=(163/25.4,height/25.4))
        self.rows=collections.defaultdict(list)
        self.cols=collections.defaultdict(list)
        self.text(3.1,4.6,tag.lower(),11.02,True,ha='left')
        self.text(7.8,4.65,title,9.42,True,ha='left')
        if sub:self.text(159.9,4.7,sub,6.85,col=mid,ha='right')
        self.rule(3.1,8.2,159.9,8.2,line,.62)
    def tr(self,x,y):return (x/self.w,1-y/self.h)
    def text(self,x,y,s,size=7.1,bold=False,col=ink,ha='center',**kw):
        return self.fig.text(*self.tr(x,y),str(s),size=size,fontweight='bold' if bold else 'normal',
                         ha=ha,va='center',color=col,linespacing=1.02,**kw)
    def rule(self,x,y,x2,y2,col=line,lw=.5,style='-',z=2):
        self.fig.add_artist(Line2D([x/163,x2/163],[1-y/self.h,1-y2/self.h],
              color=col,lw=lw,ls=style,transform=self.fig.transFigure,zorder=z,solid_capstyle='butt'))
    def dot(self,x,y,col,ms=4,m='o',edge='none',lw=.65):
        self.fig.add_artist(Line2D([x/163],[1-y/self.h],marker=m,ls='',mfc=col,mec=edge,mew=lw,ms=ms,
                  transform=self.fig.transFigure,zorder=3))
    def box(self,x,y,w,h,col,edge='none',lw=.5,z=0):
        self.fig.add_artist(Rectangle(self.tr(x,y+h),w/163,h/self.h,facecolor=col,edgecolor=edge,lw=lw,
                                      transform=self.fig.transFigure,zorder=z))
    def ax(self,x,y,w,h,off=True,group=None):
        ax=self.fig.add_axes([x/163,1-(y+h)/self.h,w/163,h/self.h])
        name='plot'+str(len(self.fig.axes))
        ax.set_gid(name)
        self.rows[(round(y,4),round(w,4),round(h,4),group)].append(name)
        self.cols[(round(x,4),round(w,4),round(h,4),group)].append(name)
        if off:ax.set_axis_off()
        else:
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(length=2,width=.55,pad=1.3,colors=mid)
        return ax
def width_by(n,margin=3.1,gutter=4.4):
    w=(163-2*margin-gutter*(n-1))/n
    return [(margin+i*(w+gutter),w) for i in range(n)]


def label(ax,x,y,s,fs=6.45,ha='center',col=ink,bold=False,**kw):
    ax.text(x,y,s,fontsize=fs,ha=ha,va='center',color=col,weight='bold' if bold else 'normal',**kw)
def scale(p,x,y,w,vals,lab=None):
    p.rule(x,y,x+w,y,line,.5)
    for v in vals:
        a=x+w*(v-vals[0])/(vals[-1]-vals[0])
        p.rule(a,y,a,y+.8,mid,.46)
        p.text(a,y+2.87,v,6.27,col=mid)
    if lab:p.text(x+w/2,y+7.33,lab,6.75)
L,R=3.1,159.9
S=['F1','F2','F3','F4']
mc=[sky]+[grey]*5
fog='#D8DFE3';other='#71818B'
def small(p,x,y,s,col=ink,bold=False,ha='center',fs=6.4):
    p.text(x,y,s,fs,bold,col,ha)
def key(p,x,y,color,txt,mk='s',ms=4.3):
    p.dot(x,y,color,ms,mk)
    p.text(x+2.19,y,txt,6.57,ha='left')
def compass(p,x,y):
    p.rule(x,y,x+2.65,y,mid,.63);p.rule(x,y,x,y-2.65,mid,.63)
    small(p,x+3.90,y,'1');small(p,x,y-4.08,'2')
    small(p,x+2.57,y+3.12,'UMAP',mid,fs=6.22)
lim=(-12,26,-16.5,20.5)
def submap(p,x,y,w,mask,j=-1,kind=0,loc=False,group='target'):
    z=lim if j==-1 else (xy[j,0],xy[j,0]+8,xy[j,1],xy[j,1]+8)
    h=w*(z[3]-z[2])/(z[1]-z[0])
    a=p.ax(x,y,w,h,group=group)
    a.set(xlim=z[:2],ylim=z[2:])
    inside=(coords[:,0]>=z[0])&(coords[:,0]<z[1])&(coords[:,1]>=z[2])&(coords[:,1]<z[3])
    if j!=-1:mask=mask&(cat==j)&(mapq>=0)
    scale0=(w/52 if j<0 else w/15)
    sizes=scale0**1.42
    if kind in [0,1,5] or j==-1:
        a.scatter(*coords[inside].T,s=.5*sizes,c=fog,lw=0,rasterized=True)
    if j==-1:
        for idx in [3,2,1,0]:
            here=mask & ((cat==idx) if idx!=3 else (cat>=3))
            a.scatter(*coords[here].T,c=(colors+[other])[idx],s=(2.52 if idx!=3 else .93)*sizes,lw=0,alpha=.94,rasterized=True)
        if loc:
            if loc==True:
                a.add_patch(Rectangle((-2,9),12,11,lw=.56,fc='none',ec=mid))
            for jj in [1] if loc==True else loc:
                a.add_patch(Rectangle(xy[jj],8,8,lw=.61,fc='none',ec=colors[jj]))
    else:
        hue=colors[j]
        if kind in (0,1,2,5):
            a.scatter(*coords[mask].T,c=hue,s=2.49*sizes,lw=0,alpha=.89,rasterized=True)
        else:
            counts=cube[j,kind-3] if kind in (3,4) else None
            for yy,xx in zip(*np.where(counts)):
                a.add_patch(Rectangle((z[0]+xx*.5,z[2]+yy*.5),.493,.493,lw=0,fc=wash(hue,.19+.81*counts[yy,xx]/29)))
        p.box(x,y,w,h,'none',line,.49,5)
    return a

from matplotlib.collections import PolyCollection
def side(p,x,y,w,j):
    submap(p,x,y,w,(cat==j)&(mapq>=0),loc=[j],group='locator')
def terrace(p,x,y,w,j,version,stat=-1,fold=None):
    # The same axes, camera and vertical scale are used for all three cell types.
    ang=[(2.72,.99,-.51,1.4),(2.7,1.38,-.68,1.36),(2.98,.62,-.25,1.68),(2.74,1.17,-.62,1.07)][version]
    def pr(x,y,h=0):
        return np.stack([x*ang[0]+y*ang[1],x*ang[2]+y*ang[3]+h*.53],axis=-1)
    span=8*(ang[0]+ang[1])
    h=w*24.6/(span+5.78)
    a=p.ax(x,y,w,h,group='relief'+str(stat) if fold==None else 'fold'+str(fold))
    a.set(xlim=(-4.96,span+.82),ylim=(-2.8,21.8))
    a.add_patch(Polygon(pr(*np.array([[0,0],[8,0],[8,8],[0,8]]).T),fc='#F8FAFB',ec=line,lw=.51))
    for n in range(0,9,2):
        for g0 in [np.array([[n,0],[n,8]]),np.array([[0,n],[8,n]])]:
            a.plot(*pr(*g0.T).T,c='#D8E0E5',lw=.32,zorder=1)
    zz=cube[j].copy()
    if fold!=None:
        mask=(mapq>=0)&(fno==fold)&(cat==j)
        xx,yy=np.floor(2*(coords[mask]-xy[j])).astype(int).T
        zz=np.array([np.bincount((yy*16+xx)[mapq[mask]==st],minlength=256).reshape(16,16) for st in [1,0]])
        assert zz.sum()==nt[j,fold] and zz[0].sum()==nq[j,fold]
    if stat>=0:zz[1-stat]=0
    Y,X=np.where(zz.sum(axis=0))
    depth=Y*ang[3]+X*ang[2]
    polys=[];cc=[]
    for i in np.argsort(-depth,kind='stable'):
        xx,yy=X[i],Y[i];a1,a2=zz[:,yy,xx]
        pos=np.array([[.028,.028],[.472,.028],[.472,.472],[.028,.472]])+[xx*.5,yy*.5]
        for lo,hi,co in [(0,a2,wash(colors[j],.28)),(a2,a1+a2,colors[j])]:
            if lo==hi:continue
            base=pr(*pos.T,lo);top=pr(*pos.T,hi)
            for poly,co0 in [(np.array([base[1],base[2],top[2],top[1]]),np.array(to_rgb(co))*.826),
                       (np.array([base[0],base[1],top[1],top[0]]),co),(top,wash(co,.85))]:
                polys.append(poly);cc.append(co0)
            assert top[:,1].max()<=a.get_ylim()[1],(j,w,a.get_ylim(),top)
    if polys:a.add_collection(PolyCollection(polys,facecolors=cc,edgecolors=cc,linewidths=.26,zorder=3))
    if w>25:
        a.plot([-1.21,-1.21],[0,15.9],color=mid,lw=.5)
        for lvl in [0,15,30]:
            a.plot([-1.65,-.91],[lvl*.53]*2,color=mid,lw=.48)
            label(a,-1.96,lvl*.53,lvl,6.22,'right',mid)
    else:
        a.plot([-1.21,-1.21],[0,15.9],color=mid,lw=.49)
        for lvl in [0,30]:a.plot([-1.84,-.91],[lvl*.53]*2,color=mid,lw=.48)
def heat(p,x,y,w,j,stat,kind=0,group='top'):
    n=cube[j].sum(0) if stat<0 else cube[j,stat]
    col=colors[j] if stat!=1 else wash(colors[j],.80)
    aa=p.ax(x,y,w,w,group=group)
    aa.set(xlim=(0,16),ylim=(0,16))
    p.box(x,y,w,w,'#F6F8F9',line,.37,-1)
    for i,b0 in zip(*np.where(n)):
        v=n[i,b0]
        if not kind:aa.add_patch(Rectangle((b0+.02,i+.02),.96,.96,fc=wash(col,.26+.74*v/29),lw=0))
        if kind==1:
            aa.add_patch(Circle((b0+.5,i+.5),.48*np.sqrt(v/29),fc=col,lw=0))
        if kind==2:
            ab=cube[j,0,i,b0]/v
            aa.add_patch(Rectangle((b0+.02,i+.02),.96,.96,fc=wash(colors[j],.12+.88*ab),lw=0))
