# Supplemental Code 2

This snapshot contains all 54 Python files, the dependency list, license
and data credits from the matching Supplemental Code 2. It covers the
Table S4f checks, Figures 2 through 7 and Supplemental Figures S1 through S7.
The [archives](../archives/README.md) contain the input tables and the
illustrative profiles for Figure 1, not the original schematic artwork.

Use [Supplemental Code 1](../replay/README.md) for the fixed-group replay
and GSE206265 analysis. The seven v1.1.0 assets are from an earlier edition
and do not replace the supplements below.

## Which check to run

- For fixed-group replay, use `replay.py all` in Supplemental Code 1.
  Use the Code 1 and Code 2 directories from the same commit.
- For the gene screen and paired simulations, run `check_evidence.py` in
  Supplemental Data 1. This checks file digests but does not recompute
  the blood results.
- For the blood endpoints and Table S4f, follow the instructions below for
  `checks.py` in Code 2. Use `blood.py` to regenerate Figure S7.
  A failed study replication criterion does not signal a failed software test.
- The paired dense/sparse timings in Figure S6 and the single-run dense
  measurements in Table S5h are archived observations, not reproducible
  wall-clock targets.

Use the revision linked in Data access. The reconstruction checks the
original [Code 1 ZIP](../replay/supplement.sha256) from the same submission.
A ZIP from another revision may fail verification even if only the
documentation changed.

## Check the sources

From this directory, run `python -B prepare.py` to verify the 57 files against
[sources.sha256](sources.sha256). No data or network connection is needed.
For a full run, download [Supplemental_Code_2.zip](../archives/Supplemental_Code_2.zip)
from this revision and match it against [supplement.sha256](supplement.sha256).
Do not repackage it.

```text
python -B prepare.py /path/to/Supplemental_Code_2.zip /new/scrive-figures
cd /new/scrive-figures
python -B verify.py
```

The destination must not exist. The command verifies the archive and the
source files against each other, then combines the public code with the
remaining files from the local ZIP. It never downloads or uploads data.
Use a short path outside the checkout. Keep the [data credits](DATA_CREDITS.md)
with derived material.

## Reconstruct the table and redraw the panels

Place the original `Supplemental_Code_1.zip` and `Supplemental_Data_1.zip`
from the [archives](../archives/README.md) beside the article's
`Supplemental_Tables_S1-S5.xlsx` in a local input directory.
Use the article workbook containing S4f, not the frozen v1.1.0 workbook.
No manuscript file is needed. The script reconstructs rare- and common-state
recall AUCs from archived groups and ranks for oral mucosa, blood and four
retrospective atlases. The development atlas is excluded. It checks the
headers, six dataset labels and all 36 cached values in `S4!A264:G270`
at absolute tolerance 1e-10. Rotation denotes PredictedClassRoundRobin.
Use the original workbook with its formula results intact.
From the prepared directory, in a fresh environment, run

```text
python -m pip install -r requirements.txt
python -B checks.py /path/to/inputs
python -B figures.py
python -B blood.py /path/to/inputs
```

Use normal Python, not `-O`. See the prepared `README.txt` for tested
versions, font requirements and individual figure commands. A successful
check reports `S4f: 36/36` and writes `output/Table_S4f.tsv`. Missing or
mismatched values cause a nonzero exit. The negative blood replication
result is a study outcome, not a software error. Outputs are written
locally under `output/` and in the figure subdirectories.

## Figure 4B

In the prepared directory, run `python -B figures.py 4` to produce
`output/Figure4.pdf` and `output/Figure4B_fold_pairs.tsv`. No prior figure
or manuscript is used. The table contains 28 state-fold pairs with the
regional counts, denominators, shares and signed differences in percentage
points. For each state the bar identifies the site with the largest absolute
change in mean share (selected minus evaluated, equal fold weights).
The four heatmap tiles show changes at that same site. Plus and minus
indicate direction, not significance. An open circle marks an observed zero.

