"""Fresh Ink / Arial at final placement size. Distances in mm, y measured from top."""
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
plt.rcParams.update({'font.family':'Arial','font.size':7.1,'axes.labelsize':7.3,'axes.linewidth':.55,
 'xtick.labelsize':6.7,'ytick.labelsize':6.7,'xtick.major.size':2.2,'ytick.major.size':2.2,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,
 'figure.dpi':115,'path.simplify':False,'figure.facecolor':'white','savefig.facecolor':'white'})
P=72/25.4
H=210.0100467
Z=H/236.
ink='#151515'; mid='#38464F'; navy='#3170A5'; sky='#377EB9'; red='#974F78'
grey='#65747D'; pale='#E2E8EC'; light='#F3F6F8'; line='#A6B6C1'; baseblue='#E2EDF6'
def wash(col,r):
    return tuple(1-r*(1-np.array(to_rgb(col))))
def args():
    return [int(i) for i in sys.argv[1:]] or list(range(61,71))
class Plate:
    def __init__(self,tag,no,height,title,sub):
        self.tag=tag
        self.id=f'{tag}{no:02}'
        self.h=height
        self.w=163
        self.fig=plt.figure(figsize=(163/25.4,height*Z/25.4))
        self.rows=collections.defaultdict(list)
        self.cols=collections.defaultdict(list)
        self.text(3.1,4.6,tag.lower(),11.02,True,ha='left')
        self.text(7.8,4.65,title,9.42,True,ha='left')
        if sub:self.text(159.9,4.7,sub,6.85,col=mid,ha='right')
        self.rule(3.1,8.2,159.9,8.2,line,.62)
    def tr(self,x,y):return (x/self.w,1-y/self.h)
    def text(self,x,y,s,size=7.1,bold=False,col=ink,ha='center',**kw):
        col={sky:navy,shared:teal,ochre:'#955820'}.get(col,col) if isinstance(col,str) else col
        return self.fig.text(*self.tr(x,y),str(s),size=size,fontweight='bold' if bold else 'normal',
                         ha=ha,va='center',color=col,linespacing=1.02,**kw)
    def rule(self,x,y,x2,y2,col=line,lw=.5,style='-',z=2):
        self.fig.add_artist(Line2D([x/163,x2/163],[1-y/self.h,1-y2/self.h],
              color=col,lw=lw,ls=style,transform=self.fig.transFigure,zorder=z,solid_capstyle='butt'))
    def dot(self,x,y,col,ms=4,m='o',edge='none',lw=.65):
        self.fig.add_artist(Line2D([x/163],[1-y/self.h],marker=m,ls='',mfc=col,mec=edge,mew=lw,ms=ms,
                  transform=self.fig.transFigure,zorder=3))
    def box(self,x,y,w,h,col,edge='none',lw=.5,z=0):
        if w==h and col=="none":x+=(1-Z)*w/2;w*=Z
        self.fig.add_artist(Rectangle(self.tr(x,y+h),w/163,h/self.h,facecolor=col,edgecolor=edge,lw=lw,
                                      transform=self.fig.transFigure,zorder=z))
    def ax(self,x,y,w,h,off=True,group=None):
        # A square crop in data units stays square on the final 163 mm print page.
        if w==h:x+=(1-Z)*w/2;w*=Z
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
teal='#247760'; shared='#28857D'; plum='#974F9F'; ochre='#B57736'; purple='#525194'
mcol=[sky,grey]
bg='#D8DFE3';muted='#B9C7CF'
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


def band(p,x,y,w,caption,rhs='',size=7.55):
    p.text(x,y,caption,size,True,ha='left')
    if rhs:p.text(x+w,y,rhs,6.65,col=mid,ha='right')
    p.rule(x,y+2.68,x+w,y+2.68,line,.5)
def frame(ax,x,y,xt,yt,labels=True):
    ax.set_axis_on()
    ax.spines[['top','right']].set_visible(False)
    for s in ['bottom','left']:
        ax.spines[s].set_color(line);ax.spines[s].set_linewidth(.54)
    ax.set(xlim=x,ylim=y,xticks=xt,yticks=yt)
    ax.tick_params(axis='both',colors=mid,labelsize=6.33,pad=1.15,length=1.87,width=.5,labelleft=labels)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.46,c=pale)
def label(ax,x,y,s,fs=6.45,ha='center',col=ink,bold=False,**kw):
    ax.text(x,y,s,fontsize=fs,ha=ha,va='center',color=col,weight='bold' if bold else 'normal',**kw)
def scale(p,x,y,w,vals,lab=None):
    p.rule(x,y,x+w,y,line,.5)
    for v in vals:
        a=x+w*(v-vals[0])/(vals[-1]-vals[0])
        p.rule(a,y,a,y+.8,mid,.46)
        p.text(a,y+2.87,v,6.27,col=mid)
    if lab:p.text(x+w/2,y+7.33,lab,6.75)
def medseg(ax,v,y,co,ms=3.5):
    u,l,m,r,t=np.percentile(v,[0,25,50,75,100])
    ax.hlines(y,u,t,color=co,lw=.56)
    ax.hlines(y,l,r,color=co,lw=2.92)
    ax.plot(m,y,'o',mfc='white',mec=ink,mew=.53,ms=ms)

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PatchCollection

L,R=3.1,159.9
S=list('SFDEKG')
mc=[sky]+[grey]*5
Q=shared;O=ochre;fog='#D8DFE3';other='#567689'
def small(p,x,y,s,col=ink,bold=False,ha='center',fs=6.4):
    p.text(x,y,s,fs,bold,col,ha)
def key(p,x,y,color,txt,mk='s',ms=4.3):
    p.dot(x,y,color,ms,mk)
    p.text(x+2.19,y,txt,6.57,ha='left')
def compass(p,x,y):
    p.rule(x,y,x+3.7,y,mid,.63);p.rule(x,y,x,y-3.7,mid,.63)
    small(p,x+5.15,y,'1');small(p,x,y-5.29,'2')
    small(p,x+2.57,y+2.39,'UMAP',mid,fs=6.22)
def caption(p,x,y,w,left,right=''):
    small(p,x,y,left,ink,True,'left',7.18)
    if right:small(p,x+w,y,right,mid,False,'right',6.44)
    p.rule(x,y+2.36,x+w,y+2.36,line,.47)


fcol=['#388E42',purple,plum,'#526471',shared,sky,ochre]
fshort=['Epi','T/NK','Mast+','B','Endo','Peri','Fib/SM']
def families_key(p,y):
    for x,lab,col in zip([4.14,22.94,37.62,63.7,76.,97.81,115.72],families,fcol):
        key(p,x,y,col,lab)
    small(p,R,y,'State class',mid,ha='right',fs=6.57)
def method_key(p,y):
    for i,x in enumerate([L,20.2,50.57,73.08,100.64,131.61]):
        small(p,x,y,S[i],mc[i],True,'left',6.85)
        small(p,x+3.28,y,m[i],ink,i==0,'left',6.57)
def paper(a,xl,yl,xt,yt):
    frame(a,xl,yl,xt,yt)
    a.grid(False)
    a.tick_params(pad=1.1,length=1.75,labelsize=6.35)
def heading(p,x,y,text):
    small(p,x,y,text,ink,True,'left',7.34)
def abox(p,x,y,w,h,co):
    p.box(x,y,w,h,co)
def rankaxis(p,x,y,w,hi=874):
    scale(p,x,y,w,[0,175,hi] if hi>175 else [0,100,175])
def idskey(p,y,mode=0):
    for i,(lab,co,mk) in enumerate(zip(['Both (23)','scRIVE only (6)','FacilityLocation only (6)','Neither (10)'],[shared,sky,grey,ochre],'o^sD')):
        key(p,[4.5,25.82,55.88,94.14][i],y,co,lab,mk,4.89)
    small(p,R,y,'Pairwise at rank 175',mid,ha='right',fs=6.6)
