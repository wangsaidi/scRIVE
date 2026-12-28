"""Use the validated AD11 table set. The comparison is always with the first AD11 proof."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
previous=here.parent
sys.path.insert(0,str(previous))
from prepare import v,old,original,root,sha,pd,np,json,zipfile
checks=here/'metadata'
base=previous/'Figure4.pdf'
