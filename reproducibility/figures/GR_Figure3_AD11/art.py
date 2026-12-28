"""Review panels, with Figure 1/2 type sizes and full-width margins."""
from data3 import *
sys.path.insert(0,str(root/'GR_Figure2_choices'))
from style import Plate,plt,fitz,Line2D,Rectangle,require_matplotlib_panel_alignment,wash,P
sys.path.remove(str(root/'GR_Figure2_choices'))
import matplotlib as mpl
width_mm=163
plt.rcParams.update({'font.family':'Arial','font.size':8.1,'xtick.labelsize':8.1,'ytick.labelsize':8.1,
    'axes.labelsize':8.1,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.5,
    'xtick.direction':'in','ytick.direction':'in','axes.unicode_minus':False})
blue='#377EB9';dark='#3170A5';green='#4DAE48';purple='#974F9F';pale='#D8DFE3'
ink='#151515';mid='#38464F';grey='#65747D';guide='#B9C3C8';light='#F1F4F6';band='#E2EDF6'
edge='#82929B';ghost='#FAFBFC';slate='#9CAEB9';violet='#804187'
cols=[blue,purple,green]; hues=[dark]*14
for j,co in zip(dt,cols):hues[j]=co
hues[7]=dark;hues[10]=dark
short=['Podocytes','Parietal epithelium','Interstitial pericytes','Thin ascending limb','Thin descending limb',
       'Papillary tip cells','B cells','Plasma cells','Conventional DCs','Mast cells','Neutrophils',
       'Non-classical mono.','Mononuclear phag.','Alt.-act. macrophages']
titles=pd.read_csv(meta/'claim_to_evidence_matrix.tsv',sep='\t').visible_panel_title_or_label.tolist()
code='SFDEKG'
class Panel(Plate):
    def __init__(self,tag,num,h,sub='',title=None):
        super().__init__(tag,num,h,'','')
        assert np.isclose(self.fig.get_figwidth()*25.4,width_mm)
        for o in list(self.fig.texts)+list(self.fig.artists):o.remove()
        self.text(3.13,4.77,tag,10,True,ha='left')
        self.text(7.84,4.77,title or titles['ABCD'.index(tag)],9.45,True,ha='left')
        self.rule(3.13,8.14,159.87,8.14,guide,.55)
        if sub:self.text(159.8,4.8,sub,col=mid,ha='right')
    def text(self,x,y,s,size=8.1,bold=False,col=ink,ha='center',**kwargs):
        return super().text(x,y,s,size,bold,col,ha,**kwargs)
    def key(self,x,y,txt,fc=grey,m='o',ec='none',sz=4.8):
        self.dot(x,y,fc,sz,m,ec)
        self.text(x+2.35,y,txt,ha='left')
    def linekey(self,x,y,col,txt,dash='--'):
        self.rule(x,y,x+5,y,col,.72,dash)
        self.text(x+6,y,txt,ha='left')
    def frame(self,x,y,w,h,xlim,ylim,xt,yt,first=True,last=True,g=None):
        ax=self.ax(x,y,w,h,False,g)
        ax.set(xlim=xlim,ylim=ylim,xticks=xt,yticks=yt)
        ax.tick_params(labelleft=first,labelbottom=last,length=1.4,width=.46,colors=mid,pad=1.15)
        for sp in ax.spines.values():sp.set_color(edge)
        return ax
    def finish(self):
        folder=D/self.tag
        folder.mkdir(exist_ok=True)
        dest=folder/self.id
        (meta/'layout').mkdir(exist_ok=True)
        self.fig.canvas.draw()
        sets=lambda gs:[ids for ids in gs.values() if len(ids)>1]
        if self.fig.axes:
            require_matplotlib_panel_alignment(self.fig,row_groups=sets(self.rows),column_groups=sets(self.cols),
                           json_out=meta/'layout'/(self.id+'.json'))
        self.fig.savefig(dest.with_suffix('.pdf'),dpi=600,metadata={'CreationDate':None,'Title':'Kidney atlas | '+self.id})
        plt.close(self.fig)
        with fitz.open(dest.with_suffix('.pdf')) as doc:
            doc[0].get_pixmap(dpi=210).save(dest.with_suffix('.png'))
        print(self.id,flush=True)
def grid(n,first=13.8,end=159.7,gap=4):
    w=(end-first-gap*(n-1))/n
    return [(first+j*(w+gap),w) for j in range(n)]
def run(tag,fn):
    for i in list(map(int,sys.argv[1:])) or range(1,11 if tag in 'AC' else 21):fn(i)
def methodkey(p,y):
    for m,x in enumerate([3.6,23,50.7,73.7,101.1,132.1]):
        p.text(x,y,code[m],8.1,True,dark if m==0 else ink,'left')
        p.text(x+2.8,y,methods[m],8.1,m==0,dark if m==0 else ink,'left')
