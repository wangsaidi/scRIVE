"""Independently recover S3 from frozen cell annotations, ranks and paired variant metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

METHODS=["scRIVE","FacilityLocation"]
FAMILIES={"Rare":("primary_rare","macro_primary_rare_recall_auc"),"Common":("common_state","macro_common_recall_auc")}
BUDGETS=np.array([.05,.10,.20,.30,.40,.60,.80])
HASHES={}


def read(p):
    assert p.name not in HASHES,p.name
    HASHES[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p,sep="\t")


def equal(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=2e-11,equal_nan=True)


def interval(x):
    v=np.asarray(x,dtype=float);assert np.isfinite(v).all()
    se=v.std(ddof=1)/np.sqrt(len(v));m=v.mean()
    return np.array([m,m-t.ppf(.975,len(v)-1)*se,m+t.ppf(.975,len(v)-1)*se,m-t.ppf(.95,len(v)-1)*se])


def auc(qual,states,orders,n):
    if not len(states):return np.nan
    ranks=qual[qual.group_id.isin(orders.index)].copy()
    ranks["rank"]=ranks.group_id.map(orders)
    first=ranks.groupby("label")["rank"].min().reindex(states).fillna(np.inf).to_numpy()
    recall=(first[:,None]<=np.ceil(n*BUDGETS)).mean(axis=0)
    return np.trapezoid(np.r_[0,recall],np.r_[0,BUDGETS])/BUDGETS[-1]


def audit(tables,cells,elig,folder,ar,output):
    HASHES.clear()
    tab={k:read(tables/f"Table_S3{k}.tsv") for k in "abcde"}
    c=read(cells);assert len(c)==32000 and c.cell_id.is_unique
    eligibility=read(elig)
    assert not eligibility.duplicated(["unit_id","label"]).any()
    deleted=read(folder/"leave_one_donor_estimates.tsv.gz").set_index(["unit_id","deleted_donor","method_id"])
    fixed=read(folder/"fixed_budget_delete_one.tsv.gz").query("comparator=='FacilityLocation'").set_index(["unit_id","deleted_donor","endpoint"])
    dm=read(folder/"donor_endpoint_metrics.tsv.gz").set_index(["unit_id","donor_id","label_family","method_id"])
    assert deleted.index.is_unique and fixed.index.is_unique and dm.index.is_unique
    pseudo={};paired={};full={};donor_aucs={};fold_aucs={};participant_sets=[]
    for unit,query in c.groupby("unit_id"):
        rc=["rank_"+m for m in METHODS];grouped=query.groupby("group_id")
        assert grouped[["donor_id",*rc]].nunique().eq(1).all().all()
        groups=grouped[["donor_id",*rc]].first()
        assert all(sorted(groups[k])==list(range(1,len(groups)+1)) for k in rc)
        q=query.groupby(["group_id","donor_id","label"]).size().rename("cells").reset_index()
        qual=q[q.cells.ge(5)&(2*q.cells>=q.group_id.map(grouped.size()))]
        donors=sorted(groups.donor_id.unique());assert len(donors)==7
        participant_sets+=donors
        for family,(flag,endpoint) in FAMILIES.items():
            srcfam="primary_rare" if family=="Rare" else "common"
            states=eligibility.loc[eligibility.unit_id.eq(unit)&eligibility[flag],"label"]
            scores=np.array([auc(qual,states,groups[k],len(groups)) for k in rc])
            delta=scores[0]-scores[1];full[unit,family]=delta;fold_aucs[unit,family]=scores[0]
            b=tab["b"].set_index(["Query unit","Label family"]).loc[(unit,family)]
            equal([*scores,delta,len(states),len(groups),len(donors)],b[["scRIVE AUC","FacilityLocation AUC","Paired delta","Eligible states","Total groups","Query donors"]])
            for donor in donors:
                local=qual.loc[qual.donor_id.eq(donor)]
                targets=states[states.isin(local.label)]
                values=[auc(local,targets,groups[k],len(groups)) for k in rc]
                for m,v in zip(METHODS,values):
                    archived=dm.loc[(unit,donor,srcfam,m)]
                    equal([len(targets),v],[archived.resolvable_label_count,archived.budget_auc])
                donor_aucs[unit,donor,family]=values[0]
                paired.setdefault(family,[]).append(values[0]-values[1])
                keep=groups.loc[groups.donor_id.ne(donor)]
                for rule,n in [("Retained action count",len(keep)),("Fixed original budget denominator",len(groups))]:
                    vals=[auc(qual,states,keep[k].rank(method="min"),n) for k in rc]
                    leave=vals[0]-vals[1]
                    if rule.startswith("Retained"):
                        equal(vals,[deleted.loc[(unit,donor,m),endpoint] for m in METHODS])
                    else:
                        v=fixed.loc[(unit,donor,endpoint)]
                        equal([leave,len(keep),n],[v.leave_one_donor_difference,v.retained_action_count,v.original_budget_denominator])
                    pseudo.setdefault((rule,family),[]).append(7*delta-6*leave)
    assert len(set(participant_sets))==len(participant_sets)==28
    for family,rows in tab["b"].groupby("Label family"):
        vals=rows["Paired delta"].to_numpy()
        nz=vals[np.abs(vals)>1e-12];sig=binomtest(int(sum(nz>0)),len(nz)).pvalue
        a=tab["a"].set_index("Label family").loc[family]
        equal([*rows[["scRIVE AUC","FacilityLocation AUC"]].mean(),vals.mean(),len(vals),sum(nz>0),len(nz),sig],
              a[["scRIVE AUC","FacilityLocation AUC","Mean delta","Folds","Positive folds","Nonzero folds","Fold sign P"]])
    for _,row in tab["c"].iterrows():
        family=row["Label family"];x=pseudo[row["Budget rule"],family];stats=interval(x)
        equal([np.mean([v for (u,f),v in full.items() if f==family]),len(x),*stats[:3]],
              row[["Full-data delta","Pseudovalues","Bias-corrected delta","Jackknife 95% lower","Jackknife 95% upper"]])
        bound=row["Common one-sided 95% lower"]
        if family=="Common" and row["Budget rule"].startswith("Retained"):equal(bound,stats[-1])
        else:assert pd.isna(bound)
    dcols=["Mean donor delta","Donor 95% lower","Donor 95% upper"]
    assert tab["d"]["Contrast reference"].eq("FacilityLocation").all()
    for _,r in tab["d"].iterrows():
        x=np.asarray(paired[r["Label family"]]);x=x[np.isfinite(x)]
        equal([len(x),*interval(x)[:3]],r[["Evaluable donors",*dcols]])
    # Variant-level AUCs are separate archived endpoints, not copies of the S3e summaries.
    fd=read(ar/"fold_ablation_metrics.tsv.gz");dd=read(ar/"donor_ablation_metrics.tsv.gz")
    mapping={"Donor-stratified":"FacilityGlobal","Global class":"FacilityDonor","Facility":"GlobalDonor"}
    for _,r in tab["e"].iterrows():
        var=r["Contrast reference"];family=r["Label family"]
        assert mapping[r["Term removed"]]==var
        f=fd.pivot(index="unit_id",columns="variant",values=FAMILIES[family][1])
        equal(f.Full_scRIVE,[fold_aucs[u,family] for u in f.index])
        v=dd[dd.label_family.eq("primary_rare" if family=="Rare" else "common")]
        a=v.pivot(index=["unit_id","donor_id"],columns="variant",values="budget_auc")
        n=v.pivot(index=["unit_id","donor_id"],columns="variant",values="resolvable_label_count")
        equal(a.Full_scRIVE,[donor_aucs[u,who,family] for u,who in a.index])
        assert n.Full_scRIVE.equals(n[var]) and a[var].notna().equals(n[var]>0)
        diff=(a.Full_scRIVE-a[var]).dropna()
        equal([(f.Full_scRIVE-f[var]).mean(),len(diff),*interval(diff)[:3]],r[["Mean fold-wide delta","Evaluable donors",*dcols]])
    result={"oral_query_cells":len(c),"folds":4,"distinct_query_donors":28,"fold_method_family_AUCs":16,
            "donor_omission_contrasts":sum(map(len,pseudo.values())),"ablation_family_contrasts":6,
            "all_22_S3_rows_verified":sum(map(len,tab.values()))==22,"max_absolute_tolerance":2e-11,"input_sha256":HASHES}
    assert result["all_22_S3_rows_verified"]
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("S3: all 22 rows checked; both budget rules, paired donor diagnostics and six ablation contrasts.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs",type=Path,help="Extracted S3_inputs directory")
    cli.add_argument("--cells",type=Path,help="Figure2a.tsv.gz from the main-figure data bundle")
    cli.add_argument("--tables",type=Path,help="Directory containing Table_S3a.tsv through Table_S3e.tsv")
    cli.add_argument("--report",type=Path,help="New verification report (JSON)")
    args=cli.parse_args()
    if __debug__ is False:cli.error("Do not use python -O: the audit requires assertions.")
    if any(vars(args).values()):
        if not all(vars(args).values()):cli.error("Provide --inputs, --cells, --tables and --report together.")
        if args.report.exists():cli.error("Choose a new --report path.")
        audit(args.tables,args.cells,args.inputs/"label_eligibility.tsv.gz",args.inputs,args.inputs,args.report)
    else:
        if not Path(__file__).with_name("build_data.py").is_file():cli.error("Use the four paths in the reproduction guide.")
        from build_data import OUT,P,QA,S
        audit(OUT,S/"F2/Figure2a.tsv.gz",P/"p43_fresh_external_validation_oral_v1/artifacts/sealed_outcome_evaluation_v1/label_eligibility.tsv.gz",
              S/"inference",P/"p50_postaudit_inference_ablation_v1/artifacts/realdata_ablation_v1",QA/"S3_scientific_audit.json")
