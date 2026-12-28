"""Shared print geometry for author proofs, in millimetres from the top left."""
from data import *
from style import Plate, small, key, scale, width_by, caption, wash, paper, method_key, require_matplotlib_panel_alignment
from style import ink,mid,grey,sky,light,line,shared,plum,red,ochre,teal,navy,pale,baseblue,muted,fog,mc,rule,fcol,P,L,R
from style import plt, Rectangle, Polygon
import matplotlib,fitz
from style import H,Z
Y=lambda y:y*Z
def start(n):
    p=Plate('S',n,276. if n==2 else 236.,'','')
    for x in [*p.fig.texts,*p.fig.artists]:x.remove()
    p.n=n
    return p
def head(p,i,y,x=L,r=R,sub=''):
    p.text(x,y+4.6/Z,'ABCD'[i],11.02,True,ha='left')
    p.text(x+4.7,y+4.65/Z,titles[p.n][i],9.42,True,ha='left')
    if sub:small(p,r,y+4.66/Z,sub,mid,ha='right',fs=6.76)
    p.rule(x,y+7.82/Z,r,y+7.82/Z,line,.62)
def txt(p,x,y,s,color=ink,b=False,ha='left',fs=6.63):
    small(p,x,y,s,color,b,ha,fs)
def center(p,x,y,s,color=ink,b=False,fs=6.61):
    small(p,x,y,s,color,b,'center',fs)
def key2(p,x,y,c,label,mk='o',ms=4.7):key(p,x,y,c,label,mk,ms)
def end(p):
    name=f'FigureS{p.n}'
    folder=out/name;folder.mkdir(exist_ok=True)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    groups=lambda d:[ids for ids in d.values() if len(ids)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=groups(p.rows),column_groups=groups(p.cols),json_out=work/(name+'_alignment.json'))
    path=folder/name
    p.fig.savefig(path.with_suffix('.pdf'),dpi=600,metadata={'CreationDate':None,'Title':name+' | scRIVE'})
    plt.close(p.fig)
