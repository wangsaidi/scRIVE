Supplementary Code 1 | Article edition of scRIVE

This is the companion code for the manuscript edition,
not a replacement for the frozen scRIVE v1.1.0 ranking software. The reviewer
kit is convenient but is not required. No raw atlas files or network access
are needed after the four public input archives have been downloaded.

1. Obtain these intact zip files from
   https://github.com/wangsaidi/scRIVE/releases/tag/v1.1.0
   scRIVE_Figures_1-7.zip
   scRIVE_KBS_panel_titles.zip
   scRIVE_KBS_Supplement_Final_S1-S6.zip
   scRIVE_S3_inputs.zip
   Place them together in a directory, called assets in the example below.
   Retain the producers' data credits included in the inputs.

2. Run from this extracted code directory:
   python prepare_inputs.py assets article_inputs.zip
   This checks the four SHA-256 hashes before creating a new local input ZIP.
   Reviewers who already have scRIVE_reviewer.zip may instead use that intact
   file in place of article_inputs.zip in each of the commands below.

3. Check the new Table S3b columns (Python standard library only):
   python small_groups.py article_inputs.zip
   The original prefix counts every whole group. The post hoc check skips
   groups with fewer than five cells, retaining rank order, the original
   absolute slot count and the original eligible-state denominator. The
   reported difference is fold-mean recall in percentage points, not AUC.

4. For the other S3 checks and figures, install the requirements in a separate
   environment. The full figure replay also requires Arial installed locally.
   python -m pip install -r requirements.txt
   python oral_replay.py article_inputs.zip --json oral_checks.json
   python review_art.py article_inputs.zip new_figure_directory
   Use a new output directory. oral_replay verifies the original oral queues,
   the cell cap, tie preference and donor-term contrasts. review_art writes
   article Figure 1 (including Visio), Figures 2, 4, 5 and 6, and the S1/S2
   plates and their exported panel values. Figures 3 and 7 use the unchanged
   KBS title-edition plates; Figure 7 has a revised caption only. The other
   supplementary plates use the frozen artwork and the article's legends.

The article workbook and supplement PDF are the reader editions. The release
contains earlier artwork, captions and table notes. Supplementary Data 1
separately provides the oral gene-screen and paired stress-test summaries.
These commands do not reconstruct reference mapping, regenerate simulated
atlases or measure curator time. See directfine.txt for the locked comparator.
