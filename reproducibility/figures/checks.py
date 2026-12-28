"""Read archived outcomes, independently aggregate the tables and verify the decision."""
from pathlib import Path
from zipfile import ZipFile
import sys, io, numpy as np, pandas as pd, openpyxl
here=Path(__file__).resolve().parent
S,F,R,G='scRIVE','FacilityLocation','PredictedClassRoundRobin','FacilityGlobal'
def audit(folder):
    if not __debug__: raise RuntimeError("Run without -O to retain all checks.")
    w=openpyxl.load_workbook(folder/'Supplemental_Tables_S1-S5.xlsx',data_only=True,read_only=True)
    data=ZipFile(folder/'Supplemental_Data_1.zip')
    def table(n,i,j,k):return [row for row in w['S'+str(n)].iter_rows(min_row=i,max_row=j,max_col=k,values_only=True)]
    def blood(n):return pd.read_csv(data.open('GSE206265_'+n+'.tsv'),sep='\t')
    def eq(a,b):np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=1e-10)
    oral=pd.read_csv(here/'oral_fold_metrics.tsv.gz',sep='\t')
    t=oral.groupby('method_id')[['rare_auc','common_auc']].mean()
    q=oral.pivot(index='unit_id',columns='method_id',values='common_auc')
    assert q.shape==(4,14) and not q.isna().any().any()
    worst=q.sub(q[F],axis=0).min()
    order=t.rare_auc[worst>-.02].sort_values(ascending=False).index.tolist()
    for method,ra,ca,diff,ok,rank in table(2,45,58,6):
        eq([ra,ca,diff],[*t.loc[method],worst[method]])
        assert ok==(method in order) and rank==(order.index(method)+1 if ok else None)
    print('S2c: four archived fold AUCs for each of 14 queues, fold margins and ranks verified.')
    x=blood('metrics').set_index(['method','fold']).sort_index()
    y=blood('protein_metrics').set_index(['method','fold']).sort_index()
    for item in x,y:assert item.shape[0]==40 and item.index.is_unique
    m=x.join(y,validate='one_to_one')
    assert not m.drop(columns=['unconfirmed_fraction']).isna().any().any()
    assert m.unconfirmed_fraction.isna().equals(m.early_source_groups.eq(0))
    keys='rare_auc common_auc two_donor_auc rare_recall20 common_recall20 two_donor20 cells20'.split()
    keys2='within_cap_cells rare_cell_cap20 rare_skip_small20 adt_evaluable adt_recall20 adt_two_donor20 early_source_groups unconfirmed_groups'.split()
    means=m.groupby(level=0).mean()
    for met,*row in table(3,79,88,10):
        eq(row,means.loc[met,keys+['rare_cell_cap20','adt_recall20']])
    for start,fields in [(96,keys+['rare_count20']),(143,keys2)]:
        for met,f,*row in table(3,start,start+39,10):eq(row,m.loc[(met,f),fields])
    states=blood('states')
    protein=blood('protein_states')
    cuts=np.array([0,.05,.1,.2,.3,.4,.6,.8])
    for (met,f,fam),sub in states.groupby(['method','fold','family']):
        row=m.loc[(met,f)]
        assert not sub.state.duplicated().any()
        for key,col in [('first',fam),('second','two_donor')]:
            if key=='second' and fam!='rare':continue
            recall=[(sub[key]<=np.ceil(b*row.groups)).mean() for b in cuts]
            eq(np.trapezoid(recall,cuts)/.8,row[col+'_auc'])
            eq(recall[3],row[col+('_recall20' if key=='first' else '20')])
    for (met,f),sub in protein.groupby(['method','fold']):
        row=m.loc[(met,f)]
        eq([len(sub),(sub.first_ADT<=row.slots).mean(),(sub.second_ADT<=row.slots).mean()],row[['adt_evaluable','adt_recall20','adt_two_donor20']])
    for f,state,a,b,c,d,has,u,v,budget in table(3,190,254,10):
        for met,one,two,adt in [(S,a,c,u),(F,b,d,v)]:
            rr=states.query('method==@met and fold==@f and state==@state')
            pr=protein.query('method==@met and fold==@f and state==@state')
            assert len(rr)==1 and len(pr)==int(has=='Yes')
            eq([one,two,budget],[*rr[['first','second']].iloc[0],m.loc[(met,f),'slots']])
            if len(pr):eq(adt,pr.first_ADT.iloc[0])
    delta=m.loc[S]-m.loc[F]
    assert delta.rare_auc.mean()>0 and delta.index[delta.rare_auc<0].tolist()==[4]
    assert delta.index[delta.common_auc<=-.02].tolist()==[2]
    assert (delta.two_donor_auc>0).all() and (m.loc[S].two_donor_auc>m.loc[G].two_donor_auc).all()
    print('S3g-j: 10 queues, four folds, 65 state-fold pairs. Random baseline uses archived averages.')
    names=['Oral mucosa','Blood','Kidney','Heart','Colorectal cancer','Skeletal muscle']
    from reconstruct import oral_row, blood_row, retrospective, check_print
    observed = [oral_row(folder,oral.set_index(['unit_id','method_id']),table),
                blood_row(data,table,m,states,protein),*retrospective(table)]
    rows=[[name,*values]for name,values in zip(names,observed,strict=True)]
    check_print(rows,folder/'scRIVE_Genome_Research.docx')
    assert all(r[3]>r[1] for r in rows) and sum(r[4]>r[6] for r in rows)==5 and rows[2][4]==rows[2][6]
    (here/'output').mkdir(exist_ok=True)
    pd.DataFrame(rows,columns=['Dataset']+[family+' '+method for family in ('Rare','Common') for method in (S,F,R)]).to_csv(here/'output/Table1.tsv',sep='\t',index=False)
    w.close();data.close()
    print('Table 1: 36 AUCs reconstructed from fixed oral groups, blood and retrospective ranks. Replication failed.')
    return m,states,protein
if __name__=='__main__':audit(Path(sys.argv[1]))
