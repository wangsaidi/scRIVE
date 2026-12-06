"""Redraw the article edition of Figures 5 and 6 from the unchanged public archive."""
import argparse
import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.text import Text
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Wedge
import numpy as np
import pymupdf as pdf


DIGEST="a6f82ada921e0f067984a4517918158c84d48e221b3f4f5cd1a2abae929f0c37"
TITLE6="Earlier first-donor coverage need not imply earlier second-donor coverage"
TITLES6=["First qualifying group for each rare state","Review ranks for the first and second rare states",
         "Rare-state recall across budgets under misleading scores","Groups reviewed from first to second donor hit",TITLE6]
TITLES5=["The two queues cover different colorectal states but the same muscle states",
         "Review ranks of 12 colorectal states that distinguish the two queues",
         "Marker RNA in early endothelial and pericyte groups","State coverage under group-count and cell-count budgets"]
MM=72/25.4


def module(root,n):
    directory=root/f"F{n}"
    sys.path[:0]=[str(directory),str(root)]
    spec=importlib.util.spec_from_file_location(f"locked_f{n}",directory/"render.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def six(root,out):
    m=module(root,6)
    header,label=m.header,m.label
    def heading(f,x,y,l,s): return header(f,x,y,l,TITLES6["abcde".index(l)])
    def axis(f,x,y,s,**kw):
        text={"Groups saved: second donor":"Groups saved at second-donor coverage",
              "Groups saved by scRIVE: first donor":"Groups saved at first-donor coverage"}.get(s,s)
        return label(f,x,y,text,**kw)
    m.header,m.label=heading,axis
    f=plt.figure(figsize=(m.W/25.4,m.H/25.4))
    data=[m.get("a_ordering").set_index(["prevalence","donors","signal"]),m.get("b_target_ranks"),
          m.get("c_rare_recall_auc_points"),m.get("d_confirmation_wait"),m.get("e_paired_atlas_contrasts")]
    assert list(map(len,data))==[36,1440,1080,1600,300]
    m.draw_a(f,data[0]);m.draw_b(f,data[1])
    recall_pairs(m,f,data[2])
    m.draw_d(f,data[3])
    # A common amplitude for every ridge, retaining the exact bin edges and medians.
    from matplotlib.patches import StepPatch
    ridges=[p for ax in f.axes for p in ax.patches if isinstance(p,StepPatch)]
    assert len(ridges)==16
    for ridge in ridges:
        v,edges,base=ridge.get_data()
        height=(v-base)/1.65
        assert np.isclose(height.sum(),1)
        ridge.set_data(values=base+height*.9)
        assert np.max(ridge.get_data().values-base)<=.9
    m.draw_e(f,data[4])
    f.canvas.draw()
    m.finish(f,out,6);plt.close(f)


def recall_pairs(m,f,table):
    m.header(f,2,79,"c",TITLES6[2])
    m.label(f,6.4,86.3,"Signal",size=5.7,weight="bold")
    levels=[0,.05,.10]; inks=[m.BLUE,m.TEAL,m.GOLD]
    for j,donors in enumerate([1,2,4]):
        x=15.5+j*29.6
        m.label(f,x+12.25,86.3,f"{donors} donor"+("s" if donors!=1 else ""),weight="bold")
        for i,signal in enumerate([.2,.3,.4]):
            y=89.4+i*19.3;ax=m.axes(f,x,y,24.5,16.2)
            ax.plot([0,100],[0,100],":",color=m.SLATE,lw=.55,zorder=0)
            rows=table[(table.posterior_signal==signal)&(table.donor_recurrence==donors)]
            counts=rows.groupby(["FacilityOnly","scRIVE","posterior_decoy_fraction"]).size().unstack(fill_value=0)[levels]
            assert counts.sum().tolist()==[40,40,40]
            for (u,v),n in counts.iterrows():
                # Equal area per atlas; all sectors share the actual data coordinate.
                radius=.92*np.sqrt(n.sum());box=DrawingArea(2*radius,2*radius)
                start=90.
                for value,ink in zip(n,inks):
                    if value:
                        end=start+360*value/n.sum()
                        box.add_artist(Wedge((radius,radius),radius,start,end,fc=ink,ec="none"))
                        start=end
                ax.add_artist(AnnotationBbox(box,(u,v),frameon=False,pad=0,
                                             annotation_clip=False,zorder=2 if n.sum()==1 else 1))
            ax.set(xlim=(-5,105),ylim=(-5,105),xticks=[0,50,100],yticks=[0,50,100])
            ax.tick_params(labelbottom=i==2,labelleft=j==0)
            if not j:m.label(f,6.4,y+8.1,f"{signal:.2f}",rotation=90,size=5.8,weight="bold")
    m.label(f,2.4,116.3,"scRIVE rare-recall AUC (points)",rotation=90)
    m.label(f,57.2,151.4,"Facility-only rare-recall AUC (points)")
    m.legend(f,54,157.8,[m.dot(f"{v}% decoys",c,"o") for v,c in zip([0,5,10],inks)],ncol=3)


def five(root,out):
    m=module(root,5)
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
                         "pdf.fonttype":42,"pdf.use14corefonts":False})
    # Heights in the archived drawing coordinates, followed by the retained band and its vertical scale.
    bands=[(247,61,.79),(80,74,.88),(105,93,.77),(80,71,.81)]
    w=183
    cols=[m.BLUE,m.SLATE]
    with np.load(m.DATA/"native_points.npz",allow_pickle=False) as points,pdf.open() as dest:
        page=dest.new_page(width=w*MM,height=sum(end*scale for _,end,scale in bands)*MM)
        top=0
        for j,(h,end,scale) in enumerate(bands):
            f=plt.figure(figsize=(w/25.4,h*scale/25.4),facecolor="white")
            p=m.Plate(f,h,m.INK_C)
            if j==0:
                m.panel_a(f,points)
                f.texts[1].set_text(TITLES5[0])
            if j==1:
                m.panel_b(f)
                # Keep the rows of the six-method matrix at the exact centres of the ribbon endpoints.
                rows=m.table("b_first_ranks.tsv")
                centres=16+46*(1-np.linspace(.92,.08,len(rows)))
                step=centres[1]-centres[0]
                g=p.ax(130,centres[0]-step/2,49,step*len(rows))
                m.tiles(g,rows[m.METHODS].le(175).to_numpy(),ListedColormap(["#ECF0F0",m.TEAL]),1)
                g.set_xticks(range(6),list("SFDEKG"),fontsize=6);g.xaxis.tick_top();g.set_yticks([])
                g.set_xticks(np.arange(5)+.5,minor=True);g.set_yticks(np.arange(11)+.5,minor=True)
                g.grid(which="minor",color="white",lw=.65);g.tick_params(which="both",length=0,pad=1)
                p.text(154,10.8,"Six queues at 20%",6.8,True,ha="center")
            if j==2: m.panel_c(f,points)
            if j==3:
                m.panel_d(f,points)
                for text in f.texts:
                    if text.get_text().startswith("plasma cell "):
                        text.set_text(text.get_text().replace("plasma cell","Plasma cell",1))
                for ax in f.axes:
                    for text in ax.texts:
                        if text.get_text() in ("F1","F2","F3","F4"):
                            # Put fold identifiers in their own left gutter, outside each cloud.
                            pos=ax.get_position()
                            ax.set_position([pos.x0+.018,pos.y0-.009,pos.width-.022,pos.height*.85])
                            text.set_position((-.10,.55));text.set_ha("right");text.set_va("center")
            if j:
                p.text(3,4.2,"abcd"[j],9,True);p.text(8,4.2,TITLES5[j],7.85,True)
            for a in f.axes:
                # Match the article inks, including the tissue-specific extra-state symbols.
                from matplotlib.colors import to_rgba
                import matplotlib as mpl
                tissue_ink=("#8661A4" if a.get_position().x0<.50 else "#39464D") if j==3 and a.get_position().y0<.46 else "#AA4499"
                ink={"#0869AD":m.BLUE,"#566875":m.SLATE,"#11827F":m.TEAL,"#A74476":tissue_ink}
                for artist in [*a.collections,*a.patches]:
                    face=artist.get_facecolor()
                    rgba=np.array(face,copy=True)
                    if not rgba.size: continue
                    rgba=np.atleast_2d(rgba);changed=False
                    for before,after in ink.items():
                        mask=np.isclose(rgba[:,:3],to_rgba(before)[:3],atol=.00001).all(axis=1)
                        if mask.any(): rgba[mask,:3]=to_rgba(after)[:3];changed=True
                    if changed:artist.set_facecolor(rgba if not isinstance(artist,mpl.patches.Patch) else rgba[0])
            for t in f.findobj(Text):
                if not t.get_text():continue
                if isinstance(t.get_color(),str):
                    inks={"#0869AD":cols[0],"#566875":cols[1],"#11827F":m.TEAL}
                    t.set_color(inks.get(t.get_color().upper(),t.get_color()))
                t.set_fontsize(max(7.05,t.get_fontsize()+1.45))
            buf=BytesIO()
            f.savefig(buf,format="pdf",dpi=400,metadata={"CreationDate":None,"ModDate":None})
            plt.close(f)
            with pdf.open(stream=buf.getvalue(),filetype="pdf") as band:
                clip=pdf.Rect(0,0,w*MM,end*scale*MM)
                page.show_pdf_page(pdf.Rect(0,top,w*MM,top+clip.height),band,0,clip=clip)
                top+=clip.height
        dest.save(out,garbage=4,deflate=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path,help="scRIVE_reviewer.zip or scRIVE_Figures_1-7.zip")
    ap.add_argument("output",type=Path);ap.add_argument("--only",choices=["5","6"])
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    raw=a.archive.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        with ZipFile(BytesIO(raw)) as z: raw=z.read("release-assets/scRIVE_Figures_1-7.zip")
    assert hashlib.sha256(raw).hexdigest()==DIGEST
    with TemporaryDirectory() as tmp,ZipFile(BytesIO(raw)) as z:
        root=Path(tmp)
        for name in z.namelist():
            if not name.startswith(("Figures/redraw/F5/","Figures/redraw/F6/","Figures/redraw/vector_inks.py")):continue
            if name.endswith("/"):continue
            p=root/Path(name).relative_to("Figures/redraw")
            p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(name))
        for n,fn in [(6,six),(5,five)]:
            if a.only is None or a.only==str(n): fn(root,a.output/f"Figure{n}.pdf")

if __name__=="__main__":main()
