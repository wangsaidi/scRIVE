# Reproducing the scRIVE results

Use this directory at the revision linked in the paper's Data access section.
Download each ZIP with **Download raw file**, or take the three intact ZIPs
from a checkout of that revision. Check [SHA-256 sums](SHA256SUMS.txt).
The filenames are used by the scripts. These are repository downloads,
not numbered journal supplements or the seven older v1.1.0 release assets.

| Download | What to run after extraction |
| --- | --- |
| [Fixed groups and ranking](Supplemental_Code_1.zip) | `python -B check_files.py`, then `python -B replay.py all` |
| [Table and figure scripts with plotting inputs](Supplemental_Code_2.zip) | `python -B verify.py`, then `python -B figures.py` for Figures 2-7 and S1-S6 |
| [Gene screen, paired simulations and blood summaries](Supplemental_Data_1.zip) | `python -B check_evidence.py` checks the gene and simulation summaries only |

Extract into three separate short paths and keep the original ZIPs. Follow
each README.txt for dependencies. For an alternative that checks the
public sources before combining them with the inputs, see the
[ranking guide](../replay/README.md) and [figure guide](../figures/README.md).

For Table 1, the blood analysis checks and Figure S7, put the intact
`Supplemental_Code_1.zip` and `Supplemental_Data_1.zip` beside the
article's **Supplemental Tables S1-S5** workbook. Name the workbook
`Supplemental_Tables_S1-S5.xlsx`. From the extracted figure directory run

```sh
python -B checks.py /path/to/inputs
python -B blood.py /path/to/inputs
```

These checks reconstruct 36 AUCs without a manuscript file. With a PDF,
compare `output/Table1.tsv` to Table 1 manually. If the editable manuscript
is available, the optional Word check also compares the printed values.
`Replication failed` refers to the prespecified blood criterion, not a
software error. No original mapping, new simulation or timing run is needed.

The [data credits](../../DATA_CREDITS.md) apply to the atlas-derived
material. The plotting inputs reuse previously released public atlas
derivatives, some with coded identifiers. Do not attempt reidentification.
The blood summaries derive from [GSE206265](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206265)
([Sparks et al.](https://doi.org/10.1038/s41586-022-05670-5)). They
contain no individual blood cell or participant records. No raw expression
objects, oral donor schedule or manuscript files are distributed here.
