"""Isolated Figure 6 proof. Inputs are frozen simulation outputs, not new experiments."""
from pathlib import Path
import zipfile, sys, json, shutil
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
root_dir=out.parent
work=out/'metadata'
archive=root_dir/'GR_Figure6_review'
source=archive/'source_data'
baseline=archive
baseline_files=['Figure6'+x for x in ('.pdf','.png','.svg','_caption.md','_with_legend.pdf','_with_legend.png')]
original=archive/'Figure6.pdf'
bundle=out/'source_data/SourceData_Fig6.zip'
sys.path.insert(0,str(root_dir/'GR_Figure6_AD61'))
import verify as v
sha=v.sha
matrix='claim_to_evidence_matrix.tsv'
def read(path):
    return pd.read_csv(path,sep='\t')
heads=read(work/matrix).visible_panel_title_or_label.tolist()
def check():
    assert (work/matrix).is_file()
