# scRIVE

scRIVE orders intact, donor-local groups from a single-cell atlas for expert review.
It takes group sizes, donor IDs and reference-class probabilities and returns one
deterministic queue. A larger review budget takes a longer prefix of that same
queue. scRIVE does not cluster cells, generate reference predictions or call novel cell types.

[中文教程](docs/TUTORIAL.zh-CN.md) | [Reproduction code and GSE206265](reproducibility/replay/README.md) | [Table S4f and figure code](reproducibility/figures/README.md) | [Data sources](reproducibility/datasets.tsv) | [Cite the software or manuscript](CITATION.cff)

This source package pairs the frozen scRIVE 1.1.0 algorithm with the companion materials for
*scRIVE ranks cell groups across donors for budgeted review of single-cell atlases*
by Saidi Wang, Yongle Cheng, Zhihui Sun, Chunrong Wu, Jiayuan Yan and Di Jiao.
The article companion is not a new ranking method or a replacement for the v1.1.0 release assets.

For the current article, start with the [three downloadable archives](reproducibility/archives/README.md)
and the [reviewer guide](reproducibility/figures/README.md).
For Supplemental Table S5b, the [standalone stress-test audit](reproducibility/archives/S5b/README.md)
checks all eight criteria using 4,040 archived method runs.
Use both directories from the same commit linked in Data access. Match the
original ZIPs against the [Code 1 checksum](reproducibility/replay/supplement.sha256)
and [Code 2 checksum](reproducibility/figures/supplement.sha256) before starting.
Code 1 replays the fixed-group analyses. Code 2 checks the blood results and
all 36 recall AUCs in Supplemental Table S4f and redraws Figure S7.
Use the article workbook, not the older release workbook. No Word file is needed.
Use the revision in the paper, not a moving branch or the v1.1.0 tag.

## Install and run

Start at the root of an extracted source archive or Git checkout, with Python 3.10+
in an activated virtual environment. The example requires no atlas download.

```sh
python -m pip install .
python examples/prepare_npz.py examples/cells.csv run/groups.npz
scrive-order run/groups.npz run/queue.json
python examples/review.py run/groups.npz --check run/queue.json
```

The example is **synthetic**: 21 cells, 10 groups and 3 donors. At a 20% group
budget the first two groups should be **D3:G4** and **D2:G1**. The last command
checks the entire saved queue against the Python API. Output paths must be new;
to inspect an existing run, repeat only the last command.

## Python interface

```python
import numpy as np
from scrive import build_scrive_order

with np.load("run/groups.npz", allow_pickle=False) as data:
    plan = build_scrive_order(data["probabilities"], data["group_sizes"],
                              data["group_ids"].tolist(), data["donor_ids"].tolist())
cert = plan.certificate
assert cert.all_groups_emitted_once and cert.objective_monotone
print(cert.ordered_group_ids[:2], cert.sequence_sha256)
```

For your own data, align the cells and their reference predictions by cell ID.
Supply an `n_groups x n_classes` nonnegative probability matrix with positive
row sums, positive group sizes, unique stable group IDs and one donor per group.
Do not construct these inputs from held-out outcome labels. Join the emitted
group IDs, not their positional indices, to downstream annotations.

The locked objective assigns weights of 0.50 to facility coverage, 0.30 to global
class coverage and 0.20 to within-donor class coverage. The certificate checks
the greedy queue against this objective; it does not certify biological recall.
For method constants and provenance see the [method lock](provenance/scrive_method_lock_v1.json).

## Software and evidence

| Task | Start here |
| --- | --- |
| Work through the example and inspect the certificate | [Worked tutorial](docs/TUTORIAL.zh-CN.md) |
| Locate the original atlas, DOI, version and file checksum | [Dataset registry](reproducibility/datasets.tsv) |
| Check the current source, replay with Supplemental Code 1, or inspect GSE206265 | [Replay guide](reproducibility/replay/README.md) |
| Download fixed inputs, plotting sources and aggregate outcomes | [Reproduction archives](reproducibility/archives/README.md) |
| Read the earlier edition's supplementary tables | [Earlier workbook](reproducibility/article/Supplementary_Tables_S1-S5.xlsx) |
| Check Table S4f or redraw Figures 2-7 and S1-S7 with Supplemental Code 2 | [Figure guide](reproducibility/figures/README.md) |
| Replay four real queues, check Table S3b, redraw the earlier plates or check that edition's Supplementary Data 1 | [Earlier article guide](reproducibility/article/README.md) |
| Inspect the original tabular exports and the seven frozen assets | [Release archive guide](reproducibility/README.md) |
| Build a wheel from the sdist and test a clean installation | `python scripts/verify_release.py` |

The software distribution is `scrive-review` version 1.1.0; the Python import is
`scrive`. Install from this source tree. The [BSD-3-Clause license](LICENSE)
applies to software, not to third-party atlas data. Keep the [six-atlas credit and license notice](DATA_CREDITS.md) with derived data and figures. See [data and attribution](reproducibility/README.md#data-and-attribution)
for the boundary between code, processed measurements and original accessions.
