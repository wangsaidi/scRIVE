# Earlier manuscript reproduction guide

For the newer analysis and GSE206265, see [replay](../replay/README.md). This directory preserves the earlier edition.

Use this directory for the manuscript edition. The [v1.1.0 release](https://github.com/wangsaidi/scRIVE/releases/tag/v1.1.0)
supplies immutable inputs; its original workbook, figure captions and plates are not the final article edition.
No author checkout, raw H5AD files or GitHub account is needed. The ranking software remains version 1.1.0.

## Choose a task

| Question | Material |
| --- | --- |
| What do the final S1-S5 tables actually report? | [Article workbook](Supplementary_Tables_S1-S5.xlsx), identical to the submission supplement. |
| How do I check the prespecified and post hoc oral results? | [Small-group check](code/small_groups.py) and [original queue and cell-cap checks](code/oral_replay.py). |
| What exactly does DirectFine use? | [Group-level unknown score, distances and priority](code/directfine.txt). |
| How do I reproduce the revised figures? | [Source scripts and scope by plate](code/README.txt). |
| Can I check the oral gene screen and simulation intervals? | [Supplementary Data 1](Supplementary_Data_1.zip), including the data, provenance, checksums and offline checker. |

## From the repository root

1. Download the **four unmodified ZIPs** named in [the code README](code/README.txt) from v1.1.0. Put them in a folder named `assets` at the repository root. Do not extract or rename them. Use a new output filename:

   ```sh
   python reproducibility/article/code/prepare_inputs.py assets article_inputs.zip
   python reproducibility/article/code/small_groups.py article_inputs.zip
   ```

   Both commands use only the Python standard library. The original 20% whole-group prefixes cover 7 vs 6, 8 vs 7, 8 vs 4 and 4 vs 3 rare states across the four oral folds (scRIVE vs FacilityLocation). Skipping groups of fewer than five cells while preserving the same slot counts is **post hoc**. It gives 8 vs 9, 8 vs 7, 8 vs 6 and 4 vs 4. The fold-mean differences are +18.18 and +5.51 **percentage points of recall**, not AUC. The common cell-cap check is a separate analysis.

2. For the other S3 checks and article figures, use a separate plotting environment and install Arial locally. The reference render uses Windows and Python 3.14. Use fresh output paths:

   ```sh
   python -m pip install -r reproducibility/article/code/requirements.txt
   python reproducibility/article/code/oral_replay.py article_inputs.zip --json oral_checks.json
   python reproducibility/article/code/review_art.py article_inputs.zip article_figures
   ```

   This renders Figures 1, 2, 4, 5 and 6, the Figure 1 Visio, and plates S1/S2. Figures 3 and 7 use the frozen KBS title-edition plates; the change to Figure 7 is in its caption. S3-S6 use the frozen supplementary artwork. Refer to the article supplement for final legends. Minor platform-dependent rendering differences are possible.

3. To verify Supplementary Data 1, extract it into an empty folder and run `python check_evidence.py` there (Python 3.11+ and NumPy). This checks six archived simulation estimates and 10,380 case-gene rows; it does not retrain the model, resimulate the atlases or retest individual donors.

The Table S4 heart summaries retain the source category `doublets`; Figure 4 excludes it from recurrent biological states. In the Table S5 stress grid, 1, 2 and 4 supporting donors correspond to 4, 8 and 16 true rare groups per atlas. The prespecified stress test did not pass.

Keep the [data attribution and permissions](../../DATA_CREDITS.md) with these materials. [Edition manifest](edition.json) identifies the article files and the Supplementary Code 1 members by SHA-256. No manuscript, private correspondence or author sign-off is part of this repository.
