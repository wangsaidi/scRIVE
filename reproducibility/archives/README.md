# Reproducing the scRIVE results

Use this directory at the revision linked in the paper's Data access section.
Download each ZIP with **Download raw file**, or take the three intact ZIPs
from a checkout of that revision. Check [SHA-256 sums](SHA256SUMS.txt).
The filenames are used by the scripts. These are repository downloads,
not numbered journal supplements or the seven older v1.1.0 release assets.

**Supplemental Table S5b** has its own [offline audit and per-run records](S5b/README.md).
Download the [script](S5b/verify_s5b.py) and [records](S5b/S5b_records.zip)
together. Run `python -B verify_s5b.py` from their directory. Add
`--workbook /path/to/Supplemental_Tables_S1-S5.xlsx` to compare all eight
criteria with the article workbook. This check does not use the three ZIPs
below. It reproduces the negative stress-test outcome (six of eight passed).

| Download | What to run after extraction |
| --- | --- |
| [Fixed groups and ranking](Supplemental_Code_1.zip) | `python -B check_files.py`, then `python -B replay.py all` |
| [Table and figure scripts with plotting inputs](Supplemental_Code_2.zip) | `python -B verify.py`, then `python -B figures.py` for Figures 2-7 and S1-S6 |
| [Gene screen, paired simulations and blood summaries](Supplemental_Data_1.zip) | `python -B check_evidence.py` checks the gene and simulation summaries only |

Extract into three separate short paths and keep the original ZIPs. Follow
each README.txt for dependencies. For an alternative that checks the
public sources before combining them with the inputs, see the
[ranking guide](../replay/README.md) and [figure guide](../figures/README.md).

For Supplemental Table S4f, the blood analysis checks and Figure S7, put the intact
`Supplemental_Code_1.zip` and `Supplemental_Data_1.zip` beside the
article's **Supplemental Tables S1-S5** workbook. Name the workbook
`Supplemental_Tables_S1-S5.xlsx`. From the extracted figure directory run

```sh
python -B checks.py /path/to/inputs
python -B blood.py /path/to/inputs
```

Use the original article workbook with S4f, not the v1.1.0 workbook.
`checks.py` verifies all 36 reconstructed AUCs against the cached values in
`S4!B265:G270` (absolute tolerance 1e-10), along with the dataset and
method labels. Success prints `S4f: 36/36` and writes `output/Table_S4f.tsv`.
No Word file or PDF is read. A mismatch stops execution. The blood cohort
did not meet the prespecified replication criteria; this is a study result.
No original mapping, new simulation or timing run is needed.

The [data credits](../../DATA_CREDITS.md) apply to the atlas-derived
material. The plotting inputs reuse previously released public atlas
derivatives, some with coded identifiers. Do not attempt reidentification.
The blood summaries derive from [GSE206265](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206265)
([Sparks et al.](https://doi.org/10.1038/s41586-022-05670-5)). They
contain no individual blood cell or participant records. No raw expression
objects, oral donor schedule or manuscript files are distributed here.
