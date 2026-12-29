# scRIVE replay and GSE206265 analysis

This directory contains the analysis code from Supplemental Code 1. It uses
the frozen scRIVE 1.1.0 ranking rule. It is not a new software release.
Use a short checkout path. Commands below start in this directory.

## Check the public source

```sh
python -B prepare.py
```

Only the Python standard library is needed for this check. It verifies the
file digests in [sources.sha256](sources.sha256). The public copy includes
the ranking software, analysis scripts, configurations, locks and the
GSE206265 protocol. It does not contain study matrices, participant records,
donor schedules, derived group inputs, results or manuscript files.

## Replay with the matching supplement

Download [Supplemental_Code_1.zip](../archives/Supplemental_Code_1.zip)
from the [archive directory](../archives/README.md) at this revision.
Do not substitute a GitHub source ZIP or the v1.1.0 release assets.
[The pinned SHA-256](supplement.sha256) identifies the exact archive.
Use the revision linked in Data access for both this directory and
[Code 2](../figures/README.md). Keep the original ZIP intact for the
Table S4f checks. A ZIP from another revision may fail verification even
if only the documentation changed.
Use a fresh environment (tested with Python 3.14.4 on Windows). Substitute
your local paths; the destination must not exist.

```sh
python -m pip install -r blood-requirements.txt
python -B prepare.py /path/to/Supplemental_Code_1.zip /path/to/new-replay
cd /path/to/new-replay
python -B check_files.py
python -B replay.py all
```

The helper compares the public files to the ZIP, uses this checkout for
those files and supplies the remaining inputs and historical records from
the ZIP. It never downloads data. Keep that output local. The original
archive can also be extracted and run directly. Its README.txt explains
the individual checks and optional restoration of the oral donor schedule.

- **real** recomputes dense and sparse orders for four oral folds and seven
  retrospective units. It starts at fixed groups. Some comparator orders
  are archived. It does not repeat cell mapping or donor resampling.
- **simulation** checks the archived comparisons in Figure 6.
- **exact** repeats the fixed small-instance objective calculations for
  Figure 7, not a biological recall test.

[Earlier oral sensitivity checks](oral/) use four of the seven unchanged
[v1.1.0 assets](https://github.com/wangsaidi/scRIVE/releases/tag/v1.1.0).
The [previous article edition](../article/) has older tables and artwork.
Neither is a substitute for the current supplemental inputs.

## Blood cohort

To check the archived blood results and all 36 AUCs in Supplemental Table S4f, run
[`checks.py` in Code 2](../figures/README.md#reconstruct-the-table-and-redraw-the-panels).
Use `blood.py` there for Figure S7. Neither step needs the expression object.
The following steps concern source provenance and full reanalysis only.

Read the [local protocol](GR_GSE206265/protocol.md) and the
[recorded bindings](GR_GSE206265/GR1.lock.json). The protocol is not a
public preregistration. The primary replication criterion was not met.
For the provenance check below, start here in a fresh checkout with the
dependencies above. It does not need the supplemental ZIP.

```sh
python -B restore_records.py
cd GR_GSE206265
python -B -c "import core; print(core.lock(), core.verify_archive())"
```

The first command retrieves two public metadata/source records, not the
expression object. Stop on any checksum mismatch. Do not run audit_source.py
to repeat a search of the authors' local study history.

To inspect the workflow see [mapping](GR_GSE206265/cohort.py),
[ranking](GR_GSE206265/rank.py), [evaluation](GR_GSE206265/outcomes.py)
and [assay handling](GR_GSE206265/assay_adapter.py). Only for a full
reanalysis, check the terms of [GSE206265](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206265)
and allow space for the 29.34 GB compressed object, its 72.76 GB expansion
and additional working files. From the checked GR_GSE206265 directory,
run fetch.py, unpack.py, stream.py, prepare_aliases.py, assay_adapter.py
with `--seal`, then assay_adapter.py without flags, using `python -B`.
Check the download against the receipt before unpacking. Do not use run.py
alone. The inherited scripts and version-specific tests preserve their
original environment assumptions; see Supplemental Code 1 for details.

The [software license](../../LICENSE) does not cover third-party data.
See [credits](../../DATA_CREDITS.md) and the bundled
[rdata license](GR_GSE206265/private/reader/rdata/LICENSE). The only
distributed contents of private/ are the licensed reader sources. The
Cell Ontology project supplies cl-basic (2026-06-08), unchanged under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
see [Cell Ontology](https://obophenotype.github.io/cell-ontology/).

