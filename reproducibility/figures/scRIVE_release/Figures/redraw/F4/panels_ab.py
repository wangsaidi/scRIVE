"""Selected A12/B11 native page, forked from the figure studio and proof renderer."""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

from heart_data import M, NAMES, R, SC, T

W, H = 183, 247
INK, BLUE, SLATE, PALE = "#111518", "#0067B7", "#63717B", "#D5DADD"
RC = ["#925576","#C693A9","#337F80","#82B2A9","#76749C","#B58848"]
POS = np.array([[.70,.72],[.24,.69],[.67,.37],[.34,.42],[.48,.36],[.60,.13]])


def ax(f,x,y,w,h):
    return f.add_axes([x/W,1-(y+h)/H,w/W,h/H])

def txt(f,x,y,text,sz=6.25,*,bold=False,ha="left",c=INK):
    return f.text(x/W,1-y/H,text,ha=ha,va="center",size=sz,weight="bold" if bold else "normal",color=c)

def mark(f,x,y,col,ms=3.6,shape="o"):
    f.add_artist(Line2D([x/W],[1-y/H],transform=f.transFigure,ls="",marker=shape,ms=ms,mec="none",mfc=col))

def head(f,y,letter,title):
    txt(f,3,y,letter,9,bold=True);txt(f,8,y,title,7.85,bold=True)

# Each pool is a subset of the same source rows. A fold is never encoded by a duplicated cell.

def upath(ax,start,ctrl,fill,ec="#78898E",lw=.75):
    path=MPath([start]+ctrl+[start],[1]+[4]*len(ctrl)+[79])
    ax.add_patch(PathPatch(path,fc=fill,ec=ec,lw=lw,joinstyle="round"))

def heart(ax):
    # Original conceptual frontal cutaway, right-sided anatomy on the viewer's left.
    for x,shift,h in [(.525,-.030,1.158),(.577,-.007,1.169),(.621,.016,1.151)]:
        for width,color in [(3,"#8B8180"),(1.65,"#DCC6BD")]:
            ax.plot([x,x+shift],[1.077,h],lw=width,color=color,zorder=.8,solid_capstyle="round")
    upath(ax,(.47,.80),[(.38,.98),(.45,1.12),(.56,1.12),(.71,1.14),(.76,1.01),(.71,.95),(.67,.91),(.64,.94),(.64,.98),(.65,1.05),(.52,1.06),(.53,.99),(.56,.94),(.61,.88),(.61,.81)],"#DCC6BD")
    upath(ax,(.15,.65),[(.12,.76),(.17,.94),(.17,1.03),(.19,1.06),(.24,1.06),(.27,1.03),(.26,.91),(.28,.85),(.29,.79),(.32,.70),(.22,.62),(.15,.65)],"#C6D9DF")
    upath(ax,(.13,.68),[(.08,.84),(.22,.91),(.38,.87),(.50,.93),(.65,.90),(.78,.83),(.95,.74),(.88,.48),(.80,.33),(.75,.20),(.67,.09),(.60,.055),(.47,.09),(.25,.25),(.17,.39),(.12,.47),(.09,.59),(.13,.68)],"#F0E8E2")
    upath(ax,(.17,.65),[(.12,.77),(.24,.84),(.35,.80),(.39,.78),(.40,.70),(.38,.63),(.29,.58),(.22,.58),(.17,.65)],"#DFEBEF")
    upath(ax,(.56,.70),[(.58,.80),(.72,.82),(.80,.76),(.84,.70),(.79,.62),(.73,.59),(.67,.60),(.60,.64),(.56,.70)],"#EDDFD7")
    upath(ax,(.20,.55),[(.28,.59),(.39,.61),(.44,.60),(.39,.48),(.39,.35),(.50,.23),(.39,.26),(.25,.39),(.20,.55)],"#D7E6EB")
    upath(ax,(.53,.57),[(.60,.58),(.76,.63),(.78,.59),(.78,.45),(.67,.25),(.59,.19),(.51,.25),(.46,.44),(.53,.57)],"#E9D7CE")
    ax.set(xlim=(.04,.99),ylim=(.01,1.17));ax.set_aspect("equal");ax.set_axis_off()

def heart_marks(ax,labels=False):
    heart(ax)
    for j,(x,y) in enumerate(POS):
        ax.scatter(x,y,s=24,c=RC[j],ec="white",lw=.65,zorder=4)
        if labels:
            dx,dy=[(4,3),(-4,3),(5,-1),(-6,2),(-3,-8),(4,-1)][j]
            ax.annotate(R[j],(x,y),xytext=(dx,dy),textcoords="offset points",size=6,weight="bold",ha="left" if dx>0 else "right",zorder=5,path_effects=[pe.Stroke(linewidth=1.5,foreground="white"),pe.Normal()])

def umap(f,x,y,w,h,sub,z,axlim,large=False):
    a=ax(f,x,y,w,h)
    a.scatter(z.x,z.y,s=.68 if large else .30,c=PALE,lw=0,rasterized=True)
    for st,c in zip(T,SC):
        v=sub[sub.author_label==st]
        if len(v):a.scatter(v.x,v.y,s=2.45 if large else .94,color=c,lw=0,rasterized=True)
    a.axis(axlim);a.set_aspect("equal")
    if large:
        a.set(xticks=[-10,0,10],yticks=[-10,0,10]);a.set_xlabel("UMAP 1",labelpad=.5);a.set_ylabel("UMAP 2",labelpad=.6)
    else:a.set_axis_off()

def statekey(f,y,ids=False):
    for i,(x,st,c) in enumerate(zip([8,30,47.5,73,106.2,124.5,154],NAMES,SC)):
        mark(f,x,y,c);txt(f,x+2.3,y,(str(i+1)+"  " if ids else "")+st,6)

def sixmaps(f,rows,pools,labels,counts,z,axlim,method=False):
    for j,(v,label,count) in enumerate(zip(pools,labels,counts,strict=True)):
        row,col=divmod(j,3);x=6+59.4*col;y,h=rows[row]
        # The map is always on the same side of a facet; text never overlays measured cells.
        umap(f,x+22.8,y,28.8,h,v,z,axlim)
        txt(f,x,y+h*.39,label,6.65,bold=True,c=BLUE if method and not j else INK)
        txt(f,x,y+h*.39+4.4,count,6.05)

def b11(f,avg):
    head(f,81,"b","Regional composition of recurrent states in evaluated and scRIVE-reviewed cells")
    txt(f,8,89,"Sampling sites",6.85,bold=True)
    a=ax(f,5,92,40,40.4);heart_marks(a,labels=True)
    for j,x in enumerate([68,130]):
        txt(f,x,89,["All evaluated cells","scRIVE qualifying groups"][j],6.85,bold=True)
        a=ax(f,x,93,45,38)
        for i,st in enumerate(T):
            a.scatter(range(6),[i]*6,s=1.03*avg[i,j],c=RC,ec="none")
        a.set(xlim=(-.54,5.54),ylim=(6.55,-.55),xticks=range(6),xticklabels=R,
              yticks=range(7),yticklabels=NAMES if not j else [])
        a.tick_params(axis="y",length=0,pad=3);a.spines["left"].set_visible(False)
    txt(f,69,140,"Regional share",6.05,bold=True)
    for x,v in zip([91,110,130],[10,30,60]):
        mark(f,x,140,SLATE,ms=(1.03*v)**.5);txt(f,x+3.8,140,f"{v}%",6)

def top_page(z, pools, counts, avg):
    fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor="white")
    head(fig, 5, "a", "States covered in all four folds")
    sixmaps(fig, [(9, 28.7), (39.9, 28.7)], pools, M,
              [f"{n}/{len(counts)}" for n in counts.sum()], z,
            (z.x.min()-1,z.x.max()+1,z.y.min()-1,z.y.max()+1), True)
    statekey(fig, 72)
    b11(fig,avg)
    return fig
