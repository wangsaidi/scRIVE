"""Post-run identity and arithmetic audit only. No queue or model selection."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from collections import Counter,defaultdict
from statistics import mean
from verify_results import P,V,R,txt,rows,read,check,sha,datetime,json

def main():
    io=read(P/'io_receipt.json')
    view=read(P/'assay_receipt.json')
    base=read(P/'cohort_seal.json')
    g=read(R/'primary_gate.json')
    check(io['utc']<base['utc']<view['utc']<g['utc'] and g['allow_protein'],'assessment must be enabled')
    check(io['adapter']==sha(P/'prepare_aliases.py') and view['reader']==sha(P/'assay_adapter.py'),'adapter')
    check(view['label_receipt']==sha(P/'io_receipt.json'),'receipt chain')
    raw=txt('labels.source.txt')
    labs=txt('labels.sealed.txt')
    check([io['aliases'].get(x,x) for x in raw]==labs,'only 3 reversible aliases allowed')
    donor=txt('donors.txt')
    markers=txt('protein.sealed.features.txt')
    mask=[i for i,x in enumerate(markers) if not x.lower().endswith(('iso','probe'))]
    check(len(mask)==130 and len(markers)==138,'antibody inventory')
    d,i,p=[np.fromfile(V/'input'/('protein.sealed.'+k),dtype='<i4') for k in ('counts','indices','indptr')]
    data=csr_matrix((d,i,p),shape=(len(labs),len(markers)))
    targets={z['cell.type'] for z in rows(P/'crosswalk.tsv') if z['scope']!='exclude'}
    recorded={(int(r['fold']),r['method']):r for r in rows(R/'protein_metrics.tsv')}
    status=rows(R/'states.tsv')
    result=[]; errors=[]; n=0
    for f in range(1,5):
        info=read(R/f'adt_F{f}.json')
        prefix=f'F{f}_8000'
        folder=V/'queues'/prefix
        with np.load(V/'heldout'/(prefix+'.npz')) as s:ref=s['reference'].tolist();q=s['query'].tolist()
        x=np.log1p(data[ref+q][:,mask].toarray().astype('float64'))
        x=(x.T-x.mean(1)).T
        z=(x-x[:8000].mean(0))/x[:8000].std(0)
        labels=defaultdict(list)
        for j,c in enumerate(ref):
            if labs[c] in targets:labels[labs[c]].append(j)
        code=sorted(k for k,a in labels.items() if len(a)>=20 and len({donor[ref[t]] for t in a})>=2)
        check(code==info['reference_templates'],'training template audit')
        pred=cdist(z[8000:],np.stack([z[labels[k]].mean(0) for k in code]),metric='cosine').argmin(1)
        rare={r['state'] for r in status if int(r['fold'])==f and r['family']=='rare'}
        avail=rare&set(code)
        check(avail==set(info['evaluable']),'ADT denominator')
        with np.load(folder/'part.npz') as a:
            group=a['group'].tolist(); sizes=a['sizes'].tolist(); donors=a['donor'].tolist()
        raw_hit=[Counter() for _ in sizes]; supported=[Counter() for _ in sizes]
        for j,c in enumerate(q):
            name=labs[c]
            if name in avail:
                raw_hit[group[j]][name]+=1
                if name==code[pred[j]]:supported[group[j]][name]+=1
        def hit(counts):
            return [{k for k,v in row.items() if v>=max((N+1)//2,5)} for N,row in zip(sizes,counts,strict=True)]
        raw_hit=hit(raw_hit); supported=hit(supported)
        by={}
        with np.load(folder/'orders.npz') as a:
            for m in a.files:
                pre=a[m][:(len(sizes)+4)//5].tolist()
                owners=defaultdict(set)
                for j in pre:
                    for k in supported[j]:owners[k].add(donors[j])
                covered=len(owners)
                y=sum(bool(raw_hit[j]) for j in pre)
                h=sum(bool(supported[j]) for j in pre)
                vals=(len(avail),covered/len(avail),sum(len(s)>1 for s in owners.values())/len(avail),y,y-h)
                name='RandomSingleton' if m.startswith('RandomSingleton__seed_') else m
                by.setdefault(name,[]).append(vals)
                n+=1
        for m,a in by.items():
            r=recorded[f,m]
            keys=['adt_evaluable','adt_recall20','adt_two_donor20','early_source_groups','unconfirmed_groups']
            errors.extend(abs(mean(x)-float(r[k])) for k,x in zip(keys,zip(*a),strict=True))
        result.append(dict(fold=f,rare=len(rare),adt_eligible=len(avail),scRIVE=by['scRIVE'][0][1],FL=by['FacilityLocation'][0][1]))
    check(n==436 and len(errors)==200 and max(errors)<1.e-10,'protein audit mismatch')
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script=sha(P/'verify_protein.py'),
                queues=n,metrics=len(errors),max_abs_error=max(errors),folds=result)
    (P/'protein_audit.json').write_text(json.dumps(record,indent=2)+'\n','utf-8')
    print(record)
if __name__=='__main__':main()
