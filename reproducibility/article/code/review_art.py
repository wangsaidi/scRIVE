"""Replay the student-proof artwork from the frozen local reviewer archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
import csv, hashlib, subprocess, sys
import pymupdf as pdf
from lxml import etree as ET
import render_article as article


def change(path, before, after):
    s=path.read_text(encoding="utf8")
    assert s.count(before)==1,(path,before)
    path.write_text(s.replace(before,after),encoding="utf8")


def extract(archive, asset, root):
    raw=archive.read("release-assets/"+asset+".zip")
    assert hashlib.sha256(raw).hexdigest()=={
        "scRIVE_Figures_1-7":article.DIGEST,
        "scRIVE_KBS_panel_titles":"86d3b4fd68616713d8dffc2ba1d78339b81bbe7f02bc8dd25e3b30e822c8e4f4",
        "scRIVE_KBS_Supplement_Final_S1-S6":"71cefeb5a562c54f346c4d05784969710370a0a72c59cbf3c598aa447a901faf"}[asset]
    with ZipFile(BytesIO(raw)) as z:
        for k in z.namelist():
            assert (root/k).resolve().is_relative_to(root.resolve())
        z.extractall(root)


def figure_one(base,out):
    with pdf.open(base/"Figure1.pdf") as doc:
        page=doc[0];r,=page.search_for("?")
        page.add_redact_annot(r,fill=False)
        page.apply_redactions(images=0,graphics=0)
        assert not page.search_for("?")
        doc.save(out/"Figure1.pdf",garbage=4,deflate=True)
    name="visio/pages/page1.xml"
    with ZipFile(base/"Figure1_scRIVE.vsdx") as src,ZipFile(out/"Figure1_scRIVE.vsdx","w") as dest:
        x=ET.fromstring(src.read(name));ns={"v":x.nsmap[None]}
        cell,=[e for e in x.xpath("//v:Text",namespaces=ns) if "".join(e.itertext()).strip()=="?"]
        assert cell.getparent().get("ID")=="1008"
        cell.clear()
        for member in src.infolist():
            dest.writestr(member,ET.tostring(x,encoding="utf-8",xml_declaration=True,standalone=True)
                          if member.filename==name else src.read(member))


def main(archive,out):
    out.mkdir(exist_ok=True,parents=True)
    with ZipFile(archive) as z,TemporaryDirectory() as tmp:
        root=Path(tmp)
        for asset in ["scRIVE_Figures_1-7","scRIVE_KBS_panel_titles","scRIVE_KBS_Supplement_Final_S1-S6"]:
            extract(z,asset,root)
        titles=root/"KBS_panel_titles";rd=root/"Figures/redraw"
        figure_one(titles/"output",out)
        with (titles/"titles.tsv").open(encoding="utf8") as fp:
            for row in csv.DictReader(fp,delimiter="\t"):
                if row["panel"][0] in "24":change(rd/row["source"],row["old"],row["new"])
        change(rd/"F2/render.py","if j==2 and i<=1:","if j==2:")
        pal=rd/"F4/heart_data.py"
        change(pal,'["#A8795C", "#567B8E", "#9B721E", "#715B83", "#AA4499", "#258581", "#465D9D"]',
               '["#B85424", "#64A4C2", "#AB8507", "#493958", "#AA4499", "#12816F", "#284987"]')
        marks='["o","^","D","s","o","D","s"]'
        ab=rd/"F4/panels_ab.py"
        change(ab,".94,color=c,lw=0",f"1.3,marker={marks}[T.index(st)],color=c,lw=0")
        change(ab,"mark(f,x,y,c);txt",f"mark(f,x,y,c,shape={marks}[i]);txt")
        for i in [2,4]:
            subprocess.run([sys.executable,"-B",str(rd/f"F{i}/render.py"),str(out/f"Figure{i}.pdf")],check=True)
        article.six(rd,out/"Figure6.pdf");article.five(rd,out/"Figure5.pdf")
        sup=root/"KBS_supplement_final"
        sp=sup/"plates.py";op=sup/"oral_crc.py"
        change(sp,'a=ax(f,left+2,35,84,57);mapbase(a,cells,cols=cc,size=.52)',
                  'a=ax(f,left+2,35,84,57);mapbase(a,cells,cols=cc,size=.52);a.collections[0].set_facecolor("#BCC9CE")')
        change(sp,'("Atlas background","#CEDADE")','("Atlas background","#BCC9CE")')
        a=sp.read_text(encoding="utf8")
        lower=a.index("    a=ax(f,3,175,54,36);mapbase(a,t)")
        end=a.index("    return classes",lower)
        change(sp,a[lower:end],'''    for j,(cat,col,mark) in enumerate([("Epithelial",OCHRE,"o"),("Immune",ROSE,"^"),("Vascular",TEAL,"s")]):
        x=4+j*59
        a=ax(f,x,177,54,31);mapbase(a,t)
        dots(a,keep[keep.compartment==cat],col,s=4.2,marker=mark)
        cap(f,x+27,173,cat,ha="center",color=INK)
    cap(f,91.5,211,"Source CRC t-SNE  |  Shared coordinates",ha="center")
''')
        change(op,"f=fig(228)","f=fig(268)")
        change(op,"gridax(f,94,181,87,31,6,6)","gridax(f,76,226,104,30,6,6)")
        change(op,"cap(f,137,216,","cap(f,126,262,")
        data=out/"plot_data";data.mkdir(exist_ok=True)
        sys.path.insert(0,str(sup))
        import oral_crc,common
        common.setup()
        for i,fn in enumerate([oral_crc.s1,oral_crc.s2],1):
            fig=fn(data);fig.savefig(out/f"FigureS{i}.pdf",dpi=300,
                metadata={"Creator":"scRIVE","CreationDate":None,"ModDate":None})
            common.plt.close(fig)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
