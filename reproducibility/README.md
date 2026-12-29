# Frozen v1.1.0 inputs and original release analyses

For the current article, use the [matched archives](archives/README.md) and the article workbook. See the [replay guide](replay/README.md) for fixed groups and GSE206265 and the [figure guide](figures/README.md) for the direct check of Supplemental Table S4f and the quantitative figures. The [earlier article companion](article/README.md) predates this analysis.
The commands and TSVs below reproduce the original release. Its figure layouts and table notes predate the article edition.

The software quickstart uses synthetic data; the four oral queue checks below use a real atlas.
Nothing here retrains the reference model, rebuilds groups from H5AD or repeats the full discovery experiments.

## Contents of the repository

- [datasets.tsv](datasets.tsv): the original, unedited six-atlas registry. For the audited oral access timeline use [Table S1d](tables/Table_S1d.tsv): selector expression and reference labels were used to build the groups; query outcomes remained sealed until all four audits passed. Only the oral dataset was selected after the final method lock.
- [tables/CONTENTS.tsv](tables/CONTENTS.tsv): 21 table sections (S1-S5). Each TSV is byte-identical to the reviewed table export. [FIELDS.tsv](tables/FIELDS.tsv) defines units; [SOURCES.tsv](tables/SOURCES.tsv) records hashes and original author-archive paths, **not** download URLs.
- [audit_s3.py](audit_s3.py): independently checks 22 S3 rows using cell annotations, frozen queue ranks and archived variant endpoints.
- [assets.sha256](assets.sha256): exact filenames and byte digests for the seven companion files. No GitHub account, DOI or permanent URL is assumed.

## Companion files

Put the files you received with this release in a sibling directory named `release-assets/`. From the repository root:

```sh
python scripts/check_bundle.py
python scripts/check_bundle.py --assets ../release-assets
```

The second command checks all seven files, including the Excel workbook and its TSV export. Only the attachments relevant to an analysis need to be unpacked. Extract the figure, title and S3 input ZIPs into a common directory named `work/` below the repository root, preserving their top-level directory names.

| Material | Release attachment | Use |
| --- | --- | --- |
| Figures 1-7: processed inputs, Python renderers, original workflow Visio, real-queue replay | `scRIVE_Figures_1-7.zip` | Produces `work/Figures/`; includes per-dataset source references and the original-title figure set. |
| KBS title revision, including editable Figure 1 | `scRIVE_KBS_panel_titles.zip` | Produces `work/KBS_panel_titles/`; use together with `work/Figures/` to draw the KBS edition. A title revision is not another experiment. |
| Supplementary Figs. S1-S6: rendering code, data and individual figures | `scRIVE_KBS_Supplement_Final_S1-S6.zip` | Produces `work/KBS_supplement_final/`. |
| Supplementary Figs. S1-S6 with legends | `Supplementary_Figures_S1-S6_credited.zip` | Original submission PDF plus standalone data credits. |
| Tables S1-S5 | `Supplementary_Tables_S1-S5_credited.zip`, `Supplementary_Tables_S1-S5_TSV.zip` | Unmodified original workbook and matching TSVs, each with the credit notice. |
| Six archived inputs for Table S3 | `scRIVE_S3_inputs.zip` | Produces `work/S3_inputs/`. The annotated cells come from Figure 2a, not a second copy of the atlas. |

## Real queue replay and Table S3

First install scRIVE as in the [quickstart](../README.md). The independent audit also needs NumPy 2+, pandas and SciPy. For the commands below use Python 3.11+ in a separate audit environment if your base software environment is older. From the repository root:

```sh
python -m pip install -r reproducibility/requirements-audit.txt
python work/Figures/paper_replay/check.py
python reproducibility/audit_s3.py --tables reproducibility/tables --cells work/Figures/redraw/F2/data/Figure2a.tsv.gz --inputs work/S3_inputs --report work/s3-check.json
```

Expected: four whole-donor queue sequences match in full, and all 22 S3 rows pass. Use a new report path on a second run. S3a,b compare scRIVE with FacilityLocation across four folds from **one** external atlas. S3c deletes donors and keeps fold-wide labels fixed. S3d keeps all donors in the queue but scores each donor's resolvable labels. S3e instead compares full scRIVE with two-term variants. Positive donor-level contrasts are not independent replication of the primary endpoint.

## Drawing the figures

For an exact visual comparison use the Windows/Python 3.14 lockfiles and the Arial fonts in the figure guides; cross-platform glyphs may differ. In a dedicated plotting environment, with the current directory still at the repository root:

```sh
python -m pip install -r work/Figures/requirements-windows-py314.lock
python work/Figures/reproduce.py check-lock
python work/KBS_panel_titles/build.py --source work/Figures --out work/kbs-redraw
python work/KBS_panel_titles/verify.py --source work/Figures --out work/kbs-redraw
```

For the supplement, use its separate environment and lockfile:

```sh
python -m pip install -r work/KBS_supplement_final/requirements-windows-py314.lock
python work/KBS_supplement_final/draw.py --out work/supp-redraw
```

Use the included figure-specific READMEs for pixel comparisons, individual panels and source provenance. Table hashes verify the frozen exports; only S3 has an independent raw-endpoint reconstruction in this repository.

## Data and attribution

Read [DATA_CREDITS.md](../DATA_CREDITS.md) for the six dataset-specific decisions, original producers, exact versions, and the boundary between CC BY 4.0 processed deposits and restricted source material. Every companion ZIP includes the same notice. For the API checks and verified source hashes see the [version evidence](version_rights_evidence.json).

The repository contains synthetic example cells and derived publication tables, not raw expression atlases. Figure attachments include selected processed coordinates, annotations, group ranks and marker measurements from the cited studies. Use the version-specific accession and publisher DOI in [datasets.tsv](datasets.tsv) to obtain the original data and consult the source's reuse conditions. Do not apply the software's BSD license to third-party data. No manuscript, cover letter, Git credentials or proprietary font files are needed to run the package.
