"""Bind the approved evidence to the integrated workflow before rendering any artwork."""
import sys
from pathlib import Path
work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent))
from common import *
from zipfile import ZipFile,ZIP_DEFLATED
checks=work/'metadata'
source=work/'source_data'
heads=['Oral cell populations at a 20% group budget',
       'Review order of qualifying groups',
       'Marker co-detection in scRIVE-selected groups']
ordered=[b[b.label==name].sort_values(['unit_id','group_id']) for name in case]
blocks=[list(v.groupby('unit_id')) for v in ordered]
