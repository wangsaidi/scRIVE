"""Reconcile the eight archived tables without modifying either publication series."""
import sys, json, zipfile, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
root=out.parent
old=root/'GR_Figure4_review'
original=old/'Figure4.pdf'
meta=out/'metadata'
spec=importlib.util.spec_from_file_location('heartcheck',root/'GR_Figure4_AD6/verify.py')
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
sha=v.sha
titles=['Cardiac state coverage at a 20% group budget','Regional composition of recurrent states',
        'Lineage markers in selected nuclei','Cardiomyocyte encounters and state coverage']
