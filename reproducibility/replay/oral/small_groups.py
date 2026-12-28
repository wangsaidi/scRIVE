"""Table S3b. Count eligible rare states in frozen queues; do not refit or rerank."""
from collections import Counter, defaultdict
import csv
import gzip
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile


def read(z, asset, member):
    with ZipFile(BytesIO(z.read("release-assets/"+asset))) as a:
        text = gzip.decompress(a.read(member)).decode("utf-8-sig")
    return csv.DictReader(StringIO(text), delimiter="\t")


def recount(kit):
    groups, eligible = defaultdict(Counter), defaultdict(set)
    with ZipFile(kit) as z:
        for row in read(z, "scRIVE_Figures_1-7.zip", "Figures/redraw/F2/data/Figure2a.tsv.gz"):
            groups[row["unit_id"], row["group_id"]][row["label"]] += 1
        ranks = list(read(z, "scRIVE_Figures_1-7.zip", "Figures/redraw/F2/data/all_group_ranks.tsv.gz"))
        for row in read(z, "scRIVE_S3_inputs.zip", "S3_inputs/label_eligibility.tsv.gz"):
            if row["primary_rare"].lower() in {"1", "true"}:
                eligible[row["unit_id"]].add(row["label"])
    output = {}
    for fold, rare in sorted(eligible.items()):
        ranked = [r for r in ranks if r["unit_id"] == fold]
        k = (len(ranked)+4)//5
        out = {"eligible": len(rare), "slots": k}
        for method in ("scRIVE", "FacilityLocation"):
            assert sorted(int(r[method]) for r in ranked) == list(range(1, len(ranked)+1))
            ordered = [groups[fold, r["group_id"]] for r in sorted(ranked, key=lambda r: int(r[method]))]
            assert all(ordered)
            full = [g for g in ordered if sum(g.values()) >= 5]
            assert len(full) >= k
            for name, queue in (("prespecified", ordered), ("post_hoc_skip", full)):
                hits = {s for g in queue[:k] for s, n in g.items() if s in rare and n >= 5 and 2*n >= sum(g.values())}
                out.setdefault(name, {})[method] = len(hits)
        output[fold] = out
    result = {"folds": output, "mean_difference_percentage_points": {}}
    for key in ("prespecified", "post_hoc_skip"):
        result["mean_difference_percentage_points"][key] = 100 * sum(
            (r[key]["scRIVE"]-r[key]["FacilityLocation"])/r["eligible"] for r in output.values()
        )/len(output)
    return result


if __name__ == "__main__":
    print(json.dumps(recount(Path(sys.argv[1])), indent=2))
