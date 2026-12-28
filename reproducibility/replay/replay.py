"""Offline replay for the Genome Research submission. No fitting or new scenarios."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import sys, itertools, importlib, json, argparse, hashlib
from pathlib import Path
from check_files import check
here=Path(__file__).resolve().parent
tree=here/'Publication/paper/submission/scrive_open_world_q1_v1'
fixed=here/'fixed'
def phase(n):
    (p,)=tree.glob('p%d_*'%n)
    return p
def read(f):
    return json.loads(f.read_bytes())
def require(condition,message):
    if not condition:
        raise ValueError(message)
def module(n,name):
    sys.path.insert(0,str(phase(n)/'scripts'))
    return importlib.import_module(name)

def audit():
    for n,name in [(44,'run_multisystem_retrospective_v1'),(45,'run_theory_simulation_v1'),
                   (46,'run_mechanism_stress_v1'),(48,'run_sparse_equivalence_benchmark_v1')]:
        module(n,name).verify_method_lock()
    print('P42: 53/53. Original P44, P45, P46 and P48 method checks passed.')
    q=phase(43)
    for name,base in [('dataset_evaluation_lock_v1',tree),('execution_pipeline_lock_v1',q)]:
        lock=read(q/'locks'/(name+'.json'))
        require(len(lock['locked_file_hashes'])==lock['locked_file_count'],name)
        for rel,sha in lock['locked_file_hashes'].items():
            path=base/rel
            if not path.exists() and rel=='artifacts/source_schema_audit_v1/donor_schedule.tsv':
                print('P43 public donor schedule not materialized. Run restore_oral.py with the S1c H5AD for full P43 verification.')
                continue
            require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,rel)
    if (q/'artifacts/source_schema_audit_v1/donor_schedule.tsv').exists():
        module(43,'run_c19_label_free_selector_v1').verify_lock()
        print('P43: 53/53. Original execution lock passed.')

def real(ref):
    import numpy as np
    p50=module(50,'run_realdata_ablation_v1')
    from scrive_p42.method import build_scrive_order as dense
    from scrive_p41.donor_robust import build_donor_robust_facility_order as variant
    from scrive_exact import build_scrive_order as sparse
    from threadpoolctl import threadpool_limits
    cuts=np.array([0,.05,.1,.2,.3,.4,.6,.8])
    S,F='scRIVE','FacilityLocation'
    def count(hits,order):
        return hits[order].any(axis=0).sum()
    def metric(hits,order):
        y=[count(hits,order[:int(np.ceil(b*len(order)))]) for b in cuts]
        return y[3],np.trapezoid(np.array(y)/hits.shape[1],cuts)/.8
    checks=0
    deltas=[]
    units=sorted(fixed.glob('C*.npz'))
    require(len(units)==11,'expected four oral and seven retrospective units')
    for file in units:
        unit=file.stem
        with np.load(file,allow_pickle=False) as f:
            v={k:f[k] for k in f.files}
        ids,donors,sizes=tuple(v['ids'].tolist()),tuple(v['donors'].tolist()),v['sizes']
        keys={g:i for i,g in enumerate(ids)}
        raw=v['roots'].astype(float)**2
        prob=raw/raw.sum(axis=1,keepdims=True)
        with threadpool_limits(limits=1):
            a=dense(prob,sizes,ids,donors)
            b=sparse(prob,sizes,ids,donors)
        require(a.order_indices==b.order_indices,unit+' dense/sparse order')
        for key in ('marginal_gains','objective_values'):
            np.testing.assert_allclose(getattr(a.certificate,key),getattr(b.certificate,key),rtol=0,atol=1e-10)
        orders={S:np.array(b.order_indices),F:v[F]}
        if unit.startswith('C19'):
            np.testing.assert_array_equal(orders[S],v[S])
        else:
            orders.update({m:v[m] for m in ('DirectFine','CoreSetKCenter','EntropyQueue')})
            orders['GreedyLargest']=np.lexsort((v['ids'],-sizes))
            orders['FacilityDonor']=np.array(variant(raw,sizes,ids,donors,neighbor_count=32,rarity_exponent=0.,
                                        global_class_weight=0.,donor_class_weight=2/7).order_indices)
            for m in ('PredictedClassRoundRobin','DonorClassRoundRobin'):
                orders[m]=np.array([keys[k] for k in p50.round_robin_order(m,raw,sizes,ids,donors)])
        metrics={}
        slots=int(np.ceil(.2*len(ids)))
        for m,o in orders.items():
            np.testing.assert_array_equal(np.sort(o),np.arange(len(ids)))
            for fam in ('rare','common'):
                metrics[m,fam]=metric(v[fam],o)
        if unit.startswith('C19'):
            fold=int(unit[-1])-1
            for j,fam in enumerate(('rare','common')):
                row=ref['S3b'][fold+4*j]
                require(row[1]==unit,unit)
                np.testing.assert_allclose([v[fam].shape[1],len(ids),metrics[S,fam][1],metrics[F,fam][1]],row[3:7],rtol=0,atol=1e-10)
            r=ref['oral20'][fold]
            for j,m in enumerate((S,F)):
                o=orders[m]
                cap=o[np.cumsum(sizes[o])<=1600]
                skip=o[sizes[o]>=5][:slots]
                np.testing.assert_equal([metrics[m,'rare'][0],count(v['rare'],cap),count(v['rare'],skip)],[r[j+2],r[j+4],r[j+8]])
            deltas.append(metrics[S,'rare'][1]-metrics[F,'rare'][1])
        else:
            for row in ref['S4a']:
                if row[1]!=unit:continue
                m,fam=row[2:4]
                n,auc=metrics[m,fam]
                np.testing.assert_allclose([len(ids),slots,v[fam].shape[1],n,auc,auc-metrics[F,fam][1]],row[4:10],atol=1e-10,rtol=0)
                checks+=1
            detail=[row for row in ref['S4e'] if row[0]==unit]
            require(len(detail)==2,unit+' S4e')
            for row in detail:

                o=orders[row[1]]
                cap=o[np.cumsum(sizes[o])<=3456]
                np.testing.assert_equal([slots,sizes[o[:slots]].sum(),count(v['rare'],o[:slots]),len(cap),sizes[cap].sum(),count(v['rare'],cap)],row[3:9])
        print('%s: groups %d, slots %d, rare coverage S/F %d/%d of %d, AUC %.6f/%.6f'%
              (unit,len(ids),slots,metrics[S,'rare'][0],metrics[F,'rare'][0],v['rare'].shape[1],metrics[S,'rare'][1],metrics[F,'rare'][1]))
    require(checks==126 and len(deltas)==4,'incomplete unit coverage')
    print('S3b, 126 rows of S4a, S4e and 11 order checks passed; oral rare AUC difference %.6f'%np.mean(deltas))

def simulation(ref):
    import numpy as np
    import pandas as pd
    def frame(name):return pd.read_csv(fixed/(name+'.tsv'),sep='\t')
    a=frame('a_ordering')
    b=frame('b_target_ranks')
    ranks=b.pivot(index=['prevalence','donors','signal','seed'],columns='method',values='last_target_rank')
    require(len(ranks)==720,'S5a paired atlases')
    require(len(a)==len(ref['S5a'])==36 and len(b)==1440,'S5a grid')
    require((b.first_target_rank.isna()==b.last_target_rank.isna()).all(),'S5a incomplete ranks')
    for row in ref['S5a']:
        sub=a[(a.prevalence==row[0])&(a.donors==row[1])&(a.signal==row[2])]
        pts=ranks.loc[tuple(row[:3])]
        np.testing.assert_equal([len(pts),int(pts.isna().all(axis=1).sum())],row[3:5])
        require(len(sub)==1,'S5a duplicated setting')
        np.testing.assert_allclose(sub.iloc[0,3:].values,row[5:9])
        np.testing.assert_equal([sum(row[5:9]),row[8]],[2*len(pts),2*row[4]])
    c=frame('c_rare_recall_auc_points')
    groups=c.groupby(list(c.columns[:3]),sort=True)
    require(len(groups)==27 and len(c)==1080,'S5b grid')
    for row,(k,x) in zip(ref['S5b'],groups,strict=True):
        diff=x.scRIVE-x.FacilityOnly
        np.testing.assert_allclose([*k,len(x),x.scRIVE.mean(),x.FacilityOnly.mean(),diff.mean(),
            (diff>1e-8).sum(),(abs(diff)<=1e-8).sum(),(diff< -1e-8).sum()],row[:10],atol=1e-8,rtol=0)
    d=frame('d_confirmation_wait')
    require(len(d)==1600 and (d.additional_groups==d.second_rank-d.first_rank).all(),'S5c waits')
    names={'Facility + global':'GlobalOnly','Facility + donor':'DonorOnly','Facility only':'FacilityOnly'}
    e=frame('e_paired_atlas_contrasts')
    require(len(e)==300,'S5c Figure 6e paired summaries')
    for row in ref['S5c']:
        for field,y in zip(('first_rank','second_rank'),row[2:4]):
            r=d.pivot(index=['seed','state'],columns='method',values=field)
            require(len(r)==400 and not r.isna().any().any(),'S5c incomplete')
            diff=(r[names[row[0]]]-r.scRIVE).groupby(level=0).mean().sort_index()
            saved=e[e.comparator==names[row[0]]].set_index('seed').sort_index()
            require(len(diff)==row[1] and saved.index.equals(diff.index),'S5c seed alignment')
            np.testing.assert_allclose(diff,saved[field.split('_')[0]+'_groups_saved'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(diff.mean(),y,atol=1e-9,rtol=0)
    print('S5a-c: archived 720 paired atlases, 1080 stress pairs and 1600 target-method records checked.')

def exact(ref):
    import numpy as np
    theory=module(45,'run_theory_simulation_v1')
    subsets={k:list(itertools.combinations(range(12),k)) for k in (2,4,6)}
    index={k:{s:i for i,s in enumerate(sets)} for k,sets in subsets.items()}
    chains=np.asarray([(index[2][i],index[4][j],n) for n,s in enumerate(subsets[6])
        for j in itertools.combinations(s,4) for i in itertools.combinations(j,2)])
    require(chains.shape==(83160,3),'chain count')
    passed=np.zeros(2,int)
    for instance in range(50):
        rows=ref['S5f'][instance*3:instance*3+3]
        seed=theory.stable_seed('exact',instance)
        rng=np.random.default_rng(seed)
        p=rng.dirichlet(np.ones(6),size=12)
        size=rng.integers(5,41,size=12)
        ids=tuple('E%02d'%i for i in range(12))
        donors=tuple('D%d'%(i%4) for i in range(12))
        order=theory.build_scrive_order(p,size,ids,donors).order_indices
        ctx=theory.objective_context(p,donors)
        worst=np.zeros(len(chains))
        greedy=[]
        for t,(k,ss) in enumerate(subsets.items()):
            vals=np.array([theory.objective_value(ctx,s) for s in ss])
            opt=vals.max()
            value=vals[index[k][tuple(sorted(order[:k]))]]
            np.testing.assert_equal([instance,seed,k,len(vals)],rows[t][:4])
            np.testing.assert_allclose([value,opt,100*(1-value/opt)],rows[t][4:7],atol=1e-10,rtol=0)
            worst=np.maximum(worst,1-vals[chains[:,t]]/opt)
            greedy.append(1-value/opt)
        passed+=[max(greedy)<=.01,worst.min()<=.01]
    np.testing.assert_equal(passed,[r[2] for r in ref['S5e']])
    print('S5e-f: 150 scores; chains within 1 percent, greedy and offline:',passed)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['check','real','simulation','exact','all'],nargs='?',default='all')
    task=parser.parse_args().task
    check()
    audit()
    ref=read(fixed/'table_checks.json')
    for func in (real,simulation,exact):
        if task in (func.__name__,'all'):func(ref)

