# Supplemental Code 2

This snapshot contains all 54 Python files, the dependency list, license
and data credits from the matching Supplemental Code 2. It covers the
Table 1 checks, Figures 2 through 7 and Supplemental Figures S1 through S7.
The conceptual Figure 1 files, source tables and other inputs remain in
the supplement. They are not part of this source snapshot.

Use [Supplemental Code 1](../replay/README.md) for the fixed-group replay
and GSE206265 analysis. The seven v1.1.0 assets are from an earlier edition
and do not replace the supplements below.

## Which check to run

- For fixed-group replay, use `replay.py all` in Supplemental Code 1.
  Use the Code 1 and Code 2 directories from the same commit.
- For the gene screen and paired simulations, run `check_evidence.py` in
  Supplemental Data 1. This checks file digests but does not recompute
  the blood results.
- For the blood endpoints and Table 1, follow the instructions below for
  `checks.py` in Code 2. Use `blood.py` to regenerate Figure S7.
  A failed study replication criterion does not signal a failed software test.
- The paired dense/sparse timings in Figure S6 and the single-run dense
  measurements in Table S5h are archived observations, not reproducible
  wall-clock targets.

The [earlier Code 2 snapshot](https://github.com/wangsaidi/scRIVE/tree/64039e54dd02b725afc17cca08a9edf99b74dee8/reproducibility/figures)
checks an older pair of archives. This revision matches the updated README
files and binds the reconstruction to the current [Code 1 ZIP](../replay/supplement.sha256).
The analysis, numeric checks and plotting methods are unchanged.

## Check the sources

From this directory, run `python -B prepare.py` to verify the 57 files against
[sources.sha256](sources.sha256). No data or network connection is needed.
For a full run, obtain the original ZIP matching [supplement.sha256](supplement.sha256)
from the accompanying materials. Do not repackage it.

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

Place the original `Supplemental_Code_1.zip`, `Supplemental_Data_1.zip`
and `Supplemental_Tables_S1-S5.xlsx` together in a local input directory.
Include `scRIVE_Genome_Research.docx` there to compare the printed Table 1
as well. Without Word the numerical checks still run and report the omission.
From the prepared directory, in a fresh environment, run

```text
python -m pip install -r requirements.txt
python -B checks.py /path/to/inputs
python -B figures.py
python -B blood.py /path/to/inputs
```

Use normal Python, not `-O`. See the prepared `README.txt` for tested
versions, font requirements and individual figure commands. The scripts use
archived outcomes, not a new mapping or simulation. The message
`Replication failed` describes the prespecified blood result, not a software
error. Check the exit status for execution failures. Outputs are written
locally under `output/` and in the figure subdirectories.

