# Supplemental Table S5b: independent audit of the eight criteria

Download [verify_s5b.py](verify_s5b.py) and [S5b_records.zip](S5b_records.zip)
as raw files from the same revision. Keep them together; do not unpack the ZIP.
Use Python 3.10+ and NumPy (1.24 or later). No scRIVE installation, atlas
downloads, network access or new simulation is needed.

    python -B verify_s5b.py

Optionally install openpyxl (3.1 or later) and supply the **article workbook**
with the S5b continuation, not the older v1.1.0 workbook. This check reads
saved cell values; the workbook is not changed or distributed here.

    python -B verify_s5b.py --workbook /path/to/Supplemental_Tables_S1-S5.xlsx

A successful audit prints **S5b verified: 6/8 passed. Stress test failed.**
The study required all eight criteria. Verification errors return a nonzero
exit status; reproducing the negative study result is a successful audit.
The optional comparison checks the 27 conditions in S5!A50:J76, the eight
rules, thresholds, observed statistics and decisions in D291:H298 and the
counts and final decision in row 300.

## Inputs and scope

These are archived simulation outputs only. No human cell records, new
experimental results or modified ranking code are included. The archive
contains the original protocol, registry, run receipt, three replicate
tables, three summary tables and the gate record. The script checks the ZIP
digest and the seven artifact digests in the original receipt.

| Replicate table (.tsv.gz) | Design | Method runs |
| --- | --- | ---: |
| main_grid_replicates | 27 settings x 40 atlases x 3 methods | 3,240 |
| ablation_replicates | 100 separate atlases x 4 methods | 400 |
| null_replicates | 200 within-donor permutation controls x 2 methods | 400 |

The unit of pairing is signal, donor recurrence, decoy fraction and replicate
within a table. Each method contributes one row per unit. The script checks
the planned method sets, seed schedule, duplicate and missing records and
the three archived queue flags on each row (complete permutation, monotone
objective and nonincreasing greedy gains). It does not regenerate queues
or reconstruct the underlying group order from a sequence hash.

The script integrates each recall curve from zero over the eight stored
budgets, divides by 0.20 and compares with the stored AUC. The two-donor
endpoint is undefined with only one supporting donor. The differences are
scRIVE minus FacilityOnly except for the two-donor comparison with GlobalOnly
(facility plus global coverage). The registry uses AUC units. Table S5b
reports 100 times the AUC differences, in points.

The three 95% intervals use 10,000 paired bootstrap draws in original file
order, from 360 no-decoy pairs, 720 pairs with at least two supporting donors
and 200 permutation pairs. The pooled two-donor interval, not the post hoc
fixed-grid interval, determines the decision. The check computes the
criteria from individual records before comparing with the archived gate.
The two failures are the minimum mean rare-state difference and the lower
limit for the pooled two-donor comparison. The four-method comparison
contributes to the completeness checks, not to the 720-pair bootstrap.

For the earlier summary checks and S4f, see the [archive guide](../README.md).
The three original analysis ZIPs and the seven v1.1.0 release assets are unchanged.
