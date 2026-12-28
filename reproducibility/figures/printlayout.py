"""Typography at the print size; the plotted coordinates do not change."""
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.text as mt
from matplotlib import font_manager as fm
def typeset(fig):
    mode=os.environ['PLATE']
    early=mode in ('2','3','4')
    fig.canvas.draw()
    for obj in fig.findobj(mt.Text):
        txt=obj.get_text().strip()
        if not txt:continue
        sz=obj.get_fontsize()
        if sz>=9.95 and txt in list('aAbBcCdDeE') and obj.get_fontweight() in ('bold',700,'heavy','semibold'):
            obj.set_text(txt.upper())
            obj.set_fontweight('bold')
            obj.set_fontsize(12)
            continue
        if early:continue
        if '\n' in txt:obj.set_linespacing(1.19)
        if sz<8:
            obj.set_fontsize(8.05)
            if len(txt)>2 or sz<7.45:
                fontdir=Path(os.getenv("WINDIR","C:/Windows"))/"Fonts"
                suffix=("B" if str(obj.get_fontweight()) in ("bold","700","semibold") else "")+("I" if obj.get_fontstyle()!="normal" else "")
                file=fontdir/("ARIALN"+suffix+".TTF")
                if file.exists():
                    fp=obj.get_fontproperties().copy()
                    fp.set_file(str(file));obj.set_fontproperties(fp)
                else:
                    obj.set_fontfamily(['Liberation Sans Narrow','Arial','DejaVu Sans'])
def require_matplotlib_panel_alignment(fig,row_groups,column_groups,json_out,**kw):
    if os.environ.get('LOCAL_AUDIT'):
        sys.path.insert(0,os.environ['LOCAL_AUDIT'])
        from audit_panel_alignment import require_matplotlib_panel_alignment as test
        return test(fig,row_groups=row_groups,column_groups=column_groups,json_out=json_out,**kw)
    for groups,cols in [(row_groups,(1,3)),(column_groups,(0,2))]:
        for group in groups:
            for j in cols:
                values=[{ax.get_gid():ax for ax in fig.axes}[i].get_position().extents[j] for i in group]
                if max(values)-min(values)>.003:raise ValueError('Unaligned axes',group)

