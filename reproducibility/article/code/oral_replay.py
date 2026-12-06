"""Recount the oral Table S3 checks directly from the unmodified v1.1.0 reviewer ZIP."""
import argparse
import io
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

def read_tsv(z, name):
    with z.open(name) as f:
        return pd.read_csv(f,sep="\t",compression="gzip" if name.endswith(".gz") else None)

def replay(inputs, reverse):
    ix=np.argsort(inputs["group_ids"])
    ids=inputs["group_ids"][ix]
    p=inputs["probabilities"][ix]
    p=p/p.sum(axis=1,keepdims=True)
    _,donors=np.unique(inputs["donor_ids"][ix],return_inverse=True)
    n,c=p.shape;d=1+max(donors)
    root=np.sqrt(p)
    dists,indices=NearestNeighbors(n_neighbors=min(n,32),metric="cosine",algorithm="brute").fit(root).kneighbors(root)
    sim=np.maximum(0,1-dists)
    fac=np.zeros(n);glob=np.zeros(c);by=np.zeros((d,c));taken=np.zeros(n,dtype=bool)
    order=[];ties=[];maxima=[]
    for i in range(n):
        gain=np.zeros(n)
        np.add.at(gain,indices.ravel(),np.maximum(sim-fac[:,None],0).ravel())
        gain=.5*gain/n+.3*np.maximum(p-glob,0).mean(axis=1)+.2*np.maximum(p-by[donors],0).mean(axis=1)/d
        gain[taken]=-np.inf;mx=gain.max()
        tied=np.flatnonzero(np.abs(gain-mx)<=1e-12)
        j=tied[-1] if reverse else tied[0]
        taken[j]=True;order.append(str(ids[j]));ties.append(int(len(tied)));maxima.append(float(mx))
        fac=np.maximum(fac,np.where(indices==j,sim,0).max(axis=1))
        glob=np.maximum(glob,p[j]);by[donors[j]]=np.maximum(by[donors[j]],p[j])
    return order,ties,maxima

def oral_from_kit(kit):
    with ZipFile(kit) as z:
        a=ZipFile(io.BytesIO(z.read("release-assets/scRIVE_Figures_1-7.zip")))
        b=ZipFile(io.BytesIO(z.read("release-assets/scRIVE_S3_inputs.zip")))
    e=read_tsv(b,"S3_inputs/label_eligibility.tsv.gz")
    cells=read_tsv(a,"Figures/redraw/F2/data/Figure2a.tsv.gz")
    folds={}
    for fold,f in cells.groupby("unit_id"):
        targets=set(e.loc[(e["unit_id"]==fold)&e["primary_rare"],"label"])
        assert len(f)==8000 and f.cell_id.is_unique
        sizes=f.groupby("group_id").size()
        ct=f.groupby(["group_id","label"]).size().rename("count").reset_index()
        ok=ct[(ct["count"]>=5)&(2*ct["count"]>=ct["group_id"].map(sizes))&ct.label.isin(targets)]
        def coverage(prefix):
            return sorted(set(ok.loc[ok["group_id"].isin(prefix),"label"]))
        k=ceil(.2*len(sizes));cap=int(.2*len(f));row={"k":k,"cell_cap":cap,"eligible":len(targets)}
        for method in ("scRIVE","FacilityLocation"):
            assert f.groupby("group_id")["rank_"+method].nunique().eq(1).all()
            rank=f.groupby("group_id")["rank_"+method].first().sort_values()
            assert rank.tolist()==list(range(1,len(sizes)+1))
            ordered=rank.index.tolist()
            ncell=int((sizes.loc[ordered].cumsum()<=cap).sum())
            row[method]={"group_budget":coverage(ordered[:k]),"cell_budget":coverage(ordered[:ncell]),
                         "subfive_in_group_budget":int((sizes.loc[ordered[:k]]<5).sum())}
            if method=="scRIVE":
                with np.load(io.BytesIO(a.read("Figures/paper_replay/"+fold+".npz"))) as inputs:
                    forward,ties,maxima=replay(inputs,False)
                    reverse,_,_=replay(inputs,True)
                assert forward==ordered
                row.update(early_near_ties=sum(v>1 for v in ties[:k]),
                           early_group_overlap=len(set(forward[:k])&set(reverse[:k])),
                           same_states_after_tie_reversal=coverage(forward[:k])==coverage(reverse[:k]),
                           zero_gain_tail_start=1+next(i for i in range(len(maxima)) if not any(maxima[i:])))
        folds[str(fold)]=row
    ab=read_tsv(b,"S3_inputs/donor_ablation_metrics.tsv.gz")
    w=ab.loc[ab.label_family.eq("primary_rare")].pivot(index=["unit_id","donor_id"],columns="variant",values="budget_auc")
    diff=(w["Full_scRIVE"]-w["FacilityGlobal"]).dropna()
    assert len(diff)==27
    means=diff.groupby("unit_id").mean()
    a.close();b.close()
    return {"oral":folds, "donor_fold_means":means.to_dict()}

def summary(facts):
    folds=list(facts["oral"].values())
    assert len(folds)==4
    means={}
    for key in ("group_budget","cell_budget"):
        means[key]=float(np.mean([(len(v["scRIVE"][key])-len(v["FacilityLocation"][key]))/v["eligible"] for v in folds]))
    return {"mean_recall_differences":means,"near_tied_steps":sum(v["early_near_ties"] for v in folds),
            "retained_groups":sum(v["early_group_overlap"] for v in folds),"total_groups":sum(v["k"] for v in folds),
            "same_rare_states_every_fold":all(v["same_states_after_tie_reversal"] for v in folds),
            "under_five_cells":{m:sum(v[m]["subfive_in_group_budget"] for v in folds) for m in ("scRIVE","FacilityLocation")}}

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reviewer_zip",type=Path)
    ap.add_argument("--json",type=Path,help="optional output including the identities of the covered states")
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        result=oral_from_kit(args.reviewer_zip)
    result.update(summary(result))
    for fold,v in result["oral"].items():
        print(fold, "eligible",v["eligible"],"group cap",v["k"],"cell cap",v["cell_cap"],
              "covered (scRIVE, FacilityLocation) group / cell",
              [(len(v["scRIVE"][key]),len(v["FacilityLocation"][key])) for key in ("group_budget","cell_budget")],
              "near ties",v["early_near_ties"],"retained",v["early_group_overlap"])
    print(json.dumps(summary(result),indent=2))
    print("Donor-specific ablation differences by fold:",result["donor_fold_means"])
    if args.json:
        args.json.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
