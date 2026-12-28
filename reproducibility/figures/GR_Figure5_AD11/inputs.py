"""Freeze the four descriptive comparisons, independently of all drawing steps."""
from pathlib import Path
import sys, zipfile, json, platform
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
checks = here / 'metadata'
prior = root / 'GR_Figure5_review'
original = prior / 'Figure5_V2.pdf'
data = prior / 'source_data'
bundle = here / 'source_data/SourceData_Fig5.zip'
sys.path.insert(0, str(root / 'GR_Figure5_AD61'))
import verify as v
sha = v.sha
titles = ['Rare states at a 20% group budget', 'First coverage of colorectal states',
          'Vascular markers in early groups', 'State coverage under a cell cap']
palette = dict(blue='#377EB9', deep='#3170A5', green='#4DAE48', purple='#974F9F',
               ink='#151515', mid='#38464F', guide='#B9C3C8', grey='#65747D',
               bg='#D3DDE3', empty='#E2E8EC', band='#E2EDF6', forest='#307636')
def table(name):
    return v.read(data / (name + '.tsv'))
