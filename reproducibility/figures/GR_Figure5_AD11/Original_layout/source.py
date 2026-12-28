"""A style-and-spacing proof of the archived Figure5_V2, not of the AD11 redesign."""
from pathlib import Path
import shutil,sys,zipfile,json
out=Path(__file__).resolve().parent
work=out/'metadata'
sys.path.insert(0,str(out.parent))
from inputs import v,table,data,prior,root,sha,original,palette
from inputs import here as parent, pd, np
source=prior/'Figure5_V2_caption.md'
colors=dict(palette, teal='#28857D', shared_state='#388E42',label='#3170A5', backing='#D6DFE4',
            plane='#F8FAFB', outline='#97AABA', points='#BBCCD6', olive='#68823F',
            magenta='#AD3868', orange='#BE642D', open_edge='#9BAFB9')
