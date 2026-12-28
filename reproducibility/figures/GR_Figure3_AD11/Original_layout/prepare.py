"""The approved D23 artwork is the comparator. Only write under Original_layout."""
import sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
import data3 as src
from data3 import pd,np,sha,root,original,prior,json
meta=out/'metadata'
titles=['Kidney groups in the scRIVE queue','Six methods at a 20% group budget',
        'Timing of kidney cell type coverage','Group composition and coverage limits']
