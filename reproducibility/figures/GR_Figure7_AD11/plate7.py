"""Native millimetres from the top. Adapted from GR_Figure7_AD61/style.py and b.py."""
from source import check
check()
from verify import *
import sys, collections
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from printlayout import require_matplotlib_panel_alignment
P=72/25.4
ink='#151515'; mid='#38464F'; navy='#285E89'; sky='#377EB9'
grey='#65747D'; pale='#E2E8EC'; light='#F5F8F9'; line='#A6B6C1'; guide='#B9C3C8'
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
shared='#28857D'; plum='#863B63'; ochre='#B57736'
muted='#B4C3CC'
rule=(0,(2.6,1.8))
def keydot(p,x,y,fc,label,ec='none',mark='o',sz=4.1):
    p.dot(x,y,fc,sz,mark,ec,.65)
    p.text(x+2.25,y,label,6.7,ha='left')
def keybox(p,x,y,fc,label):
    p.box(x,y-1,3,2,fc)
    p.text(x+4.2,y,label,6.7,ha='left')
def width_by(n,margin=3.1,gutter=4.4):
    w=(163-2*margin-gutter*(n-1))/n
    return [(margin+i*(w+gutter),w) for i in range(n)]


def frame(ax,x,y,xt,yt,labels=True):
    ax.set_axis_on()
    ax.spines[['top','right']].set_visible(False)
    for s in ['bottom','left']:
        ax.spines[s].set_color(line);ax.spines[s].set_linewidth(.54)
    ax.set(xlim=x,ylim=y,xticks=xt,yticks=yt)
    ax.tick_params(axis='both',colors=mid,labelsize=6.33,pad=.98,length=1.6,width=.5,labelleft=labels)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.39,c='#E3E9ED')
def medseg(ax,v,y,co,ms=3.5):
    u,l,m,r,t=np.percentile(v,[0,25,50,75,100])
    ax.hlines(y,u,t,color=co,lw=.56)
    ax.hlines(y,l,r,color=co,lw=2.92)
    ax.plot(m,y,'o',mfc='white',mec=ink,mew=.53,ms=ms)

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PatchCollection
terms_c=[sky,'#4DAE48','#974F9F']
term_labels=[navy,'#307636','#86468E']
tnames=['Facility','Global','Donor']
kc=[shared,sky,'#974F78']
klabel=['#206B64',navy,plum]
km=['o','s','^']
gold=ochre
L,R=3.1,159.9
def num(v,nd=2,sign=False):
    return (f'{v:+.{nd}f}' if sign else f'{v:.{nd}f}').replace('-','−')
def xtext(p,x,y,lab):p.text(x,y,lab,6.66,True)
def signs(ax,a,b,size=3.65):
    if b is not None:ax.plot(*b,marker='D',ms=size+2.55,mfc=gold,mec='white',mew=.38,zorder=7,ls='none')
    if a is not None:ax.plot(*a,marker='o',ms=size,mfc=sky,mec='white',mew=.4,zorder=8,ls='none')
def axis3(p,x,y,w,h,dx,dy,xt,yt,role='main'):
    ax=p.ax(x,y,w,h,False,role)
    frame(ax,dx,dy,xt,yt)
    return ax
def percentile(x,p):
    return np.percentile(x,p)


from scipy.stats import gaussian_kde
bms=['k = 2','k = 4','k = 6']
ticks=[0,1,2,3]
limits=(-.14,3.42)
olims=(.53,.695)
ot=[.55,.60,.65]
by_worst=np.lexsort((np.arange(50),worst))
def violin(ax,z,v,col,half=False):
    # Mirrored boundary at 0 keeps the estimate on non-negative support.
    grid=np.linspace(0,3.4,140)
    dist=gaussian_kde(v)
    h=dist(grid)+dist(-grid)
    h=.36*h/h.max()
    ax.fill_betweenx(grid,z-h,z if half else z+h,color=wash(col,.16),lw=.6,ec=col)
def rain(ax,j,kind):
    x=j+1;v=loss[:,j];col=kc[j]
    idx=np.argsort(v,kind='stable')
    # A deterministic strip; coincident zeros are never displaced in value.
    ii=np.arange(50);jitter=np.zeros(50)
    jitter[idx]=((ii*7)%17-8)/8
    if kind==0:violin(ax,x,v,col,True)
    if kind==1:violin(ax,x,v,col)
    xx=x+.2+jitter*.155 if kind==0 else x+jitter*.27
    ax.scatter(xx,v,c=col,s=5.40,marker=km[j],alpha=.84,lw=.14,ec='white')
    ax.scatter(xx[1],v[1],fc='none',s=28.4,lw=.60,ec=ink,zorder=6)
    if kind!=3:
        z=x-.05 if kind==0 else x
        ax.vlines(z,np.min(v),np.max(v),color=mid,lw=.64)
        ax.vlines(z,*np.percentile(v,[25,75]),color=mid,lw=2.58)
        ax.plot(z,np.median(v),'o',mfc='white',mec=ink,mew=.62,ms=3.12,zorder=5)

lo=best[order];hi=worst[order]
ix=np.arange(1,51);flag=np.where(hi<=1,0,np.where(lo<=1,1,2))
example=int(ix[order==1][0])
don=components[:,2]
qmap=LinearSegmentedColormap.from_list('chains',['#F2F7F7','#BBDCD6','#5EAAA0','#176557'])
classmap=LinearSegmentedColormap.from_list('global',['#F2F6F4','#B3DDB1','#73BC70','#297833'])
