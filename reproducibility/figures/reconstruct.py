"""Rebuild S4f and S7 from archived groups and ranks, not workbook summaries."""
from pathlib import Path
import io, json, hashlib
from zipfile import ZipFile
import numpy as np
import pandas as pd

S,F,R='scRIVE','FacilityLocation','PredictedClassRoundRobin'
methods=[S,F,R]
cuts=np.array([0,.05,.1,.2,.3,.4,.6,.8])
families=['rare','common']
root=Path(__file__).resolve().parent

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def match(a,b,label):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),
        atol=1e-10,rtol=0,equal_nan=True,err_msg=label)

def area(n,ranks):
    # All eligible states stay in the denominator, including unreachable states.
    x=np.asarray(ranks,float)
    require(len(x)>0 and (np.isnan(x)|((x>=1)&(x<=n)&(x==np.floor(x)))).all(),'invalid first rank')
    recalls=(x[:,None]<=np.ceil(cuts*n)).mean(axis=0)
    return np.trapezoid(recalls,cuts)/cuts[-1]

def oral_row(folder,oral,table):
    archive=folder/'Supplemental_Code_1.zip'
    require(hashlib.sha256(archive.read_bytes()).hexdigest()=='3c1f2b4fd4d0652fd18db1e667e2597ee7b1eef8eb1514aececf9ea1dade635d',
            'Code 1 must be the unmodified archive cited in Data access')
    folds={}
    with ZipFile(archive) as code:
        for f in range(1,5):
            unit=f'C19_F{f}'
            with np.load(io.BytesIO(code.read(f'fixed/{unit}.npz')),allow_pickle=False) as v:
                p=v['roots'].astype(float)**2
                # Reconstruct the P50 class cycle in a single stable sort by
                # round and size-weighted class mass, then original class index.
                top=p.argmax(axis=1)
                mass=v['sizes']@p
                inner=np.lexsort((v['ids'],-v['sizes'],-p.max(axis=1),top))
                rounds=np.empty(len(top),int)
                for label in np.unique(top):
                    members=inner[top[inner]==label]
                    rounds[members]=np.arange(len(members))
                rotation=np.lexsort((top,mass[top],rounds))
                for method in methods:
                    order=rotation if method==R else v[method]
                    require(np.array_equal(np.sort(order),np.arange(len(top))),unit+' nonpermutation')
                    for fam in families:
                        hits=v[fam][order]
                        ranks=np.where(hits.any(axis=0),1+hits.argmax(axis=0),np.nan)
                        value=area(len(order),ranks)
                        folds[unit,method,fam]=(value,len(ranks),len(order))
                        match(value,oral.loc[(unit,method),fam+'_auc'],f'{unit} {method} {fam}')
    for family,unit,_,count,n,sc,fl,delta in table(3,16,23,8):
        a,d,g=folds[unit,S,family.lower()]
        b=folds[unit,F,family.lower()][0]
        match([count,n,sc,fl,delta],[d,g,a,b,a-b],'S3b '+unit)
    return [np.mean([folds[f'C19_F{i}',method,fam][0] for i in range(1,5)])
            for fam in families for method in methods]

def blood_row(data,table,m,st,adt):
    primary=json.loads(data.read('GSE206265_primary_gate.json'))
    supported=json.loads(data.read('GSE206265_protein_gate.json'))
    keys=['method','fold','state']
    require(not st.duplicated(keys).any() and not adt.duplicated(keys).any(),'duplicate state')
    require(len(st)==1044 and len(adt)==342,'blood state records')
    names=set(m.index.get_level_values(0))-{'RandomSingleton'}
    require(set(st.method)==set(adt.method)==names and len(names)==9,'blood methods')
    groups=st.groupby(['method','fold','family'])
    proteins=adt.groupby(['method','fold'])
    rows=[]
    for fold,_,_,_,n,k,eligible,unreachable,evaluable in table(1,66,69,9):
        require(k==int(np.ceil(.2*n)),'S1e cutoff')
        for method in sorted(names):
            tag=f'{method}, fold {fold}'
            rare=groups.get_group((method,fold,'rare')).set_index('state')
            common=groups.get_group((method,fold,'common')).set_index('state')
            p=proteins.get_group((method,fold)).set_index('state')
            match([len(rare),rare['first'].isna().sum(),len(p)],[eligible,unreachable,evaluable],'S1e '+tag)
            match([m.loc[(method,fold),x]for x in ['groups','slots']],[n,k],tag)
            if method!=S:
                for group,base in [(rare,groups.get_group((S,fold,'rare'))),
                                   (common,groups.get_group((S,fold,'common'))),
                                   (p,proteins.get_group((S,fold)))]:
                    require(set(group.index)==set(base.state),'inconsistent labels '+tag)
            require(set(p.index)<=set(rare.index),'protein labels '+tag)
            match(p.first_source,rare.loc[p.index,'first'],'S7D source '+tag)
            match(p.supported20,(p.first_ADT<=k).astype(int),'S7D tiles '+tag)
            match(p.source20,(p.first_source<=k).astype(int),'S7D source flags '+tag)
            for block in (rare,common):
                match(block.covered20,(block['first']<=k).astype(int),'20% hits '+tag)
                require((block.second.isna()|(block.second>block['first'])).all(),'second rank '+tag)
            require((p.first_ADT.isna()|(p.first_ADT>=p.first_source)).all(),'ADT precedes source '+tag)
            scores=[area(n,rare['first']),area(n,common['first']),area(n,rare.second)]
            rows.append([method,fold,*scores,p.supported20.mean()])
    a=pd.DataFrame(rows,columns=['method','fold','rare','common','two','adt']).set_index(['method','fold']).sort_index()
    match(a,m.loc[a.index,['rare_auc','common_auc','two_donor_auc','adt_recall20']],'S7B and D')
    delta=a.loc[S]-a.loc[F]
    pairs=np.column_stack([v[col].to_numpy() for col in ['rare','common','two'] for v in (a.loc[S],a.loc[F],delta)])
    ref=table(3,67,71,10)
    require([r[0]for r in ref]==[1,2,3,4,'Mean'],'S3f fold identities')
    match([r[1:]for r in ref],np.vstack([pairs,pairs.mean(axis=0)]),'S3f fold values and equal-weight means')
    match(delta.rare,primary['primary_delta'],'rare decision inputs')
    match(delta.common,primary['common_delta'],'common decision inputs')
    match(delta.adt,supported['adt_recall_deltas'],'protein results')
    eps=1e-10
    passed=bool(delta.rare.mean()>eps and (delta.rare>=-eps).all() and (delta.common>-.02+eps).all())
    require(passed==primary['replication_direction'] and not passed,'replication decision')
    require(primary['allow_protein'] and not primary['stop_reasons'],'separate follow-up gate')
    print('S7: S1e, S3f, archived decisions, 1044 state ranks and 342 protein rows agree.')
    return a.groupby(level=0).mean().loc[methods,families].to_numpy().T.ravel().tolist()

def retrospective(table):
    path=root/'scRIVE_release/atlas_panels/data/S2/state_ranks.tsv.gz'
    t=pd.read_csv(path,sep='\t')
    keys=['atlas','unit','method','family']
    require(len(t)==3312 and not t.duplicated(keys+['state']).any(),'state inventory')
    stats={}
    for k,x in t.groupby(keys):
        n=int(x.groups.iloc[0])
        lim=int(np.ceil(.20*n))
        require(x.groups.eq(n).all() and x.budget.eq(lim).all(),'budget '+str(k))
        stats[k]=(n,lim,len(x),int((x.first_rank<=lim).sum()),area(n,x.first_rank))
    aa=table(4,8,133,10)
    require(len(stats)==126 and {tuple(r[:4])for r in aa}==set(stats),'S4a inventory')
    rows=[]
    for atlas,unit,method,fam,*vals in aa:
        r=stats[atlas,unit,method,fam]
        diff=r[-1]-stats[atlas,unit,F,fam][-1]
        match(vals,[*r,diff],f'S4a {unit} {method} {fam}')
        rows.append([atlas,method,fam,r[-1],diff])
    frame=pd.DataFrame(rows,columns=['atlas','method','family','auc','delta'])
    agg=frame.groupby(['atlas','method','family']).mean()
    bb=table(4,140,211,5)
    require(len(agg)==72 and {tuple(r[:3])for r in bb}==set(agg.index),'S4b inventory')
    for atlas,method,fam,*vals in bb:
        match(vals,agg.loc[(atlas,method,fam)],f'S4b {atlas} {method} {fam}')
    print('S4a/b: 3312 state records, 126 unit entries and 72 unweighted atlas summaries agree.')
    return [[agg.loc[(a,m,f),'auc']for f in families for m in methods]
            for a in ['adult_kidney','adult_heart','colorectal_cancer','skeletal_muscle']]

def check_s4f(rows, table):
    """Check the actual reader-facing summary, independently of its source cells."""
    title = table(4, 261, 261, 1)
    require(title and str(title[0][0]).split()[:1] == ['S4f'], 'S4!A261: missing S4f')
    header = ['Dataset'] + [f'{family} AUC {method}'
                            for family in ('Rare', 'Common')
                            for method in (S, F, 'Rotation')]
    block = table(4, 264, 270, 7)
    require(len(rows) == 6 and len(block) == 7, 'S4f: expected six datasets and a header')
    require([' '.join(str(x).split()) for x in block[0]] == header,
            'S4f: check the family and method labels in S4!A264:G264')
    for i, (expected, saved) in enumerate(zip(rows, block[1:], strict=True), 265):
        require(saved[0] == expected[0], f'S4f S4!A{i}: expected {expected[0]}, got {saved[0]}')
        for col, metric, value, ref in zip('BCDEFG', header[1:], saved[1:], expected[1:], strict=True):
            label = f'S4f S4!{col}{i} ({saved[0]}, {metric})'
            require(type(value) in (int, float) and np.isfinite(value) and 0 <= value <= 1,
                    f'{label}: expected a numeric AUC. Check the workbook formula cache.')
            require(abs(value - ref) <= 1e-10,
                    f'{label}: workbook {value!r}, reconstructed {float(ref)!r}')
    print('S4f: 36/36 AUCs, method labels and dataset order verified against S4!A264:G270.')

