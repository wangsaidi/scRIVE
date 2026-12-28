"""AD11 review candidates. Reuse the read-only inputs, UMAP and registration utilities."""
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'GR_Figure2_choices'))
import verify, style, a as atlas
from style import *
import verify
sys.path.remove(str(ROOT/'GR_Figure2_choices'))
D=HERE
meta=D/'metadata'
verify.meta=meta
colors=['#974F9F','#377EB9','#4DAE48']
dark=['#804187','#3170A5','#367A32']
ink='#151515'; mid='#38464F'; grey='#65747D'; line='#A7B6BF'; pale='#D8DFE3'
blue='#3170A5'; green='#43973F'; ghost='#F4F7F9'; other='#818D95'
atlas.colors=colors; atlas.mid=mid; atlas.line=line
width_mm=163
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'font.size':8.1,'axes.labelsize':8.1,'xtick.labelsize':8.1,
                     'ytick.labelsize':8.1,'text.color':ink,'axes.edgecolor':mid})
centres=[27,81.5,136]
class Board(Plate):
    def __init__(self,tag,no,h,title,note=''):
        super().__init__(tag,no,h,'','')
        assert np.isclose(self.fig.get_figwidth()*25.4,width_mm)
        for item in list(self.fig.texts):item.remove()
        self.text(1,3.5,tag,10,True,ha='left')
        self.text(6.3,3.55,title,9.4,True,ha='left')
        if note:self.text(162,3.65,note,col=mid,ha='right')
    def text(self,x,y,s,size=8.1,bold=False,col=ink,ha='center',**kw):
        return super().text(x,y,s,size,bold,col,ha,**kw)
    def key(self,x,y,txt,color=grey,m='o',edge='none',sz=4.8):
        self.dot(x,y,color,sz,m,edge)
        self.text(x+2.35,y,txt,ha='left')
    def finish(self):
        folder=D/self.tag
        folder.mkdir(exist_ok=True)
        dest=folder/self.id
        (meta/'layout').mkdir(exist_ok=True)
        self.fig.canvas.draw()
        sets=lambda gs:[ids for ids in gs.values() if len(ids)>1]
        if self.fig.axes:
            require_matplotlib_panel_alignment(self.fig,row_groups=sets(self.rows),
                column_groups=sets(self.cols),json_out=meta/'layout'/(self.id+'.json'))
        self.fig.savefig(dest.with_suffix('.pdf'),dpi=600,metadata={'CreationDate':None,'Title':'Figure 2 | '+self.id})
        plt.close(self.fig)
        with fitz.open(dest.with_suffix('.pdf')) as doc:
            doc[0].get_pixmap(dpi=210).save(dest.with_suffix('.png'))
        print(self.id,flush=True)
if __name__=='__main__':update_audit()
