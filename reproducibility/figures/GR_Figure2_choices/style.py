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
ink='#0C1319'; mid='#374650'; navy='#123874'; sky='#0077B5'; red='#D34319'
colors=['#AC134D','#00634E',red]
grey='#63717B'; pale='#DFE5E8'; light='#F2F6F8'; line='#A4B6C1'; baseblue='#E4F3F9'
mc=[navy,'#374650',grey,grey,grey,grey]
def wash(col,r):
    return tuple(1-r*(1-np.array(to_rgb(col))))
def args():
    return [int(i) for i in sys.argv[1:]] or list(range(1,21))
class Plate:
    def __init__(self,tag,no,height,title,sub):
        self.tag=tag
        self.id=f'{tag}{no:02}'
        self.h=height
        self.w=163
        self.fig=plt.figure(figsize=(163/25.4,height/25.4))
        self.rows=collections.defaultdict(list)
        self.cols=collections.defaultdict(list)
        self.text(1,3.7,tag.lower(),11,True,ha='left')
        self.text(6,3.75,title,9.4,True,ha='left')
        self.text(162,3.85,sub,7.1,col=mid,ha='right')
        self.rule(1,7.4,162,7.4,line,.64)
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
        self.cols[(round(x,4),round(w,4),round(h,4))].append(name)
        if off:ax.set_axis_off()
        else:
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(length=2,width=.55,pad=1.3,colors=mid)
        return ax
    def finish(self):
        folder=D/self.tag
        folder.mkdir(exist_ok=True)
        dest=folder/self.id
        (meta/'layout').mkdir(exist_ok=True)
        self.fig.canvas.draw()
        groups=lambda gs:[ids for ids in gs.values() if len(ids)>1]
        require_matplotlib_panel_alignment(self.fig,row_groups=groups(self.rows),column_groups=groups(self.cols),
                      json_out=meta/'layout'/(self.id+'.json'))
        self.fig.savefig(dest.with_suffix('.pdf'),dpi=450,metadata={'CreationDate':None,'Title':'Figure 2 / '+self.id})
        plt.close(self.fig)
        with fitz.open(dest.with_suffix('.pdf')) as doc:
            doc[0].get_pixmap(dpi=240).save(dest.with_suffix('.png'))
        print(self.id,flush=True)
