"""Read-only replay of paired endpoints from the saved assignments, not the scorer.
No selection, representation, tuning, ADT data, or new inferential contrast.
"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import json,csv,math,hashlib,datetime
import numpy as np
P=Path(__file__).resolve().parent
V=P/'private'
R=P/'results'
def read(p):return json.loads(p.read_text('utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))
def txt(f):return (V/'input'/f).read_text('utf-8').splitlines()
def check(b,msg):
    if not b:raise ValueError(msg)
def mean_record(l):return {k:mean(a[k] for a in l) for k in l[0]}
def traverse(order,counts,sizes,owners,r,c):
    nb=len(sizes)
    slots=(nb+4)//5
    maxcells=sum(sizes)//5
    larger=[i for i in order if sizes[i]>=5][:slots]
    def present(x):
        out=set()
        for i in x:out.update(counts[i])
        return out
    def rec(t,names):return len(set(t)&names)/len(names)
    seen=defaultdict(set)
    once=set();twice=set()
    area_r=area_c=area_d=0
    prev=(0,0,0,0)
    clipped=used=0
    upto=0
    for i in order:
        if used+sizes[i]>maxcells:break
        used+=sizes[i]
        clipped+=1
    for percent in [5,10,20,30,40,60,80]:
        stop=(percent*nb+99)//100
        for i in order[upto:stop]:
            for a in counts[i]:
                seen[a].add(owners[i])
                once.add(a)
                if len(seen[a])>=2:twice.add(a)
        upto=stop
        y=(percent,rec(once,r),rec(once,c),rec(twice,r))
        weight=(percent-prev[0])/160
        area_r+=weight*(y[1]+prev[1])
        area_c+=weight*(y[2]+prev[2])
        area_d+=weight*(y[3]+prev[3])
        if percent==20:
            rare20,common20,twice20=y[1:]
        prev=y
    cap=present(order[:clipped])
    return dict(rare_auc=area_r,common_auc=area_c,two_donor_auc=area_d,
                groups=nb,slots=slots,cells20=sum(sizes[i] for i in order[:slots]),
                rare_states=len(r),rare_recall20=rare20,common_recall20=common20,two_donor20=twice20,
                rare_cell_cap20=rec(cap,r),common_cell_cap20=rec(cap,c),
                within_cap_slots=clipped,within_cap_cells=used,skip_slots=len(larger),
                rare_skip_small20=rec(present(larger),r),common_skip_small20=rec(present(larger),c))
def main():
    run=read(P/'GR1.lock.json')
    check(all(sha(P.parent/k)==h for k,h in run['files'].items()),'changed bindings')
    co=read(P/'cohort_seal.json')
    seals=read(P/'queues_sealed.json')
    gate=read(R/'primary_gate.json')
    check(run['created_utc']<co['utc']<seals['sealed_utc']<gate['utc'],'timestamps')
    check(co['lock']==seals['lock']==sha(P/'GR1.lock.json'),'seal')
    check(all(sha(P.parent/k)==h for k,h in co['input_hashes'].items()),'source changed')
    check(sha(V/'GSE206265_covid_flu.CITEseq.Seurat.obj.RDS.gz')==co['source']['sha256']==read(V/'unpack.json')['compressed'],'source digest')
    review={(int(a['fold']),a['method']):a for a in rows(R/'metrics.tsv')}
    recalc={}
    refmap={a['cell.type']:a['node'] for a in rows(P/'crosswalk.tsv')}
    use={a['cell.type'] for a in rows(P/'crosswalk.tsv') if a['scope']!='exclude'}
    donor=txt('donors.txt')
    label=txt('labels.sealed.txt')
    participants=set()
    n=0
    for f in range(1,5):
        key=f'F{f}_8000'
        p=V/'queues'/key
        check(sha(p/'receipt.json')==seals['receipts'][str(f)],'invalid queue seal')
        receipt=read(p/'receipt.json')
        check(receipt['cohort']==sha(P/'cohort_seal.json'),'role change')
        check(co['utc']<receipt['utc']<seals['sealed_utc'],'queue time')
        check(all(sha(p/k)==h for k,h in receipt['hashes'].items()),'queue changed')
        check(all(sha(P.parent/k)==h for k,h in co['folds'][f-1]['snapshot'].items()),'input changed')
        with np.load(V/'heldout'/(key+'.npz')) as a:
            ref=a['reference'].tolist()
            q=a['query'].tolist()
            full=a['allquery'].tolist()
        block={donor[i] for i in full}
        check(not block&participants and set(q)<=set(full) and len(q)==len(set(q))==8000,'invalid query split')
        participants.update(block)
        check(len(full)==sum(a in block for a in donor),'full cohort size')
        with np.load(V/'ready'/key/'roles.npz') as a:
            check(set(a.files)=={'donors','features','reference'},'unexpected ranking information')
            dv=a['donors'].tolist()
            check(a['reference'].tolist()==[refmap.get(label[i],'') for i in ref],'reference mapping')
            check(dv[:8000]==[donor[i] for i in ref] and dv[16000:]==[donor[i] for i in q],'cell alignment')
            check(not (set(dv[:16000])&block or set(dv[:8000])&set(dv[8000:16000])),'donor overlap')
        by=defaultdict(Counter)
        for i in full:
            if label[i] in use:by[label[i]][donor[i]]+=1
        rare=set();common=set()
        for k,h in by.items():
            total=sum(h.values())
            if total*50>len(full):common.add(k)
            elif total*2000>=len(full) and total>=30 and len(h)>=3 and sum(v>=5 for v in h.values())>=2:rare.add(k)
        with np.load(p/'part.npz') as a:
            sizes=a['sizes'].tolist()
            own=a['donor'].tolist()
            group=a['group'].tolist()
        h=[Counter() for _ in sizes]
        for i,j in zip(q,group,strict=True):
            check(own[j]==donor[i],'mixed donor group')
            h[j][label[i]]+=1
        check(sizes==[sum(o.values()) for o in h],'sizes')
        hit=[{k for k,v in o.items() if v>=5 and 2*v>=size} for o,size in zip(h,sizes)]
        random=[]
        with np.load(p/'orders.npz') as a:
            for m in a.files:
                order=a[m].tolist()
                check(sorted(order)==list(range(len(sizes))),'not a permutation')
                result=traverse(order,hit,sizes,own,rare,common)
                if m.startswith('RandomSingleton__seed_'):random.append(result)
                else:recalc[f,m]=result
                n+=1
        check(len(random)==100,'random permutations')
        recalc[f,'RandomSingleton']=mean_record(random)
    check(n==436 and len(review)==40 and set(recalc)==set(review) and participants==set(donor),'inventory')
    errors=[abs(float(review[k][col])-x) for k in recalc for col,x in recalc[k].items()]
    check(all(math.isfinite(x) and x<1e-10 for x in errors),'replay differs')
    for row in rows(R/'mean.tsv'):
        for col,v in mean_record([recalc[f,row['method']] for f in range(1,5)]).items():
            check(abs(float(row[col])-v)<1e-10,'mean mismatch')
    def delta(m,k):return [round(recalc[f,'scRIVE'][k]-recalc[f,m][k],12) for f in range(1,5)]
    d=delta('FacilityLocation','rare_auc')
    c=delta('FacilityLocation','common_auc')
    check(abs(mean(d)-gate['mean_primary'])<1e-10 and abs(mean(c)-gate['mean_common'])<1e-10,'contrast')
    stop=[]
    if sum(a<0 for a in d)>=3 and mean(d)<=0:stop.append('rare loss vs FL')
    if sum(a<=-.02 for a in c)>=3 and mean(c)<=-.02:stop.append('common loss vs FL')
    for m in ('PredictedClassRoundRobin','DonorClassRoundRobin','FacilityGlobal'):
        x=delta(m,'rare_auc')
        y=delta(m,'common_auc')
        z=delta(m,'two_donor_auc')
        if sum(a<=0 and b<=0 for a,b in zip(x,y))>=3 and mean(x)<=0 and mean(y)<=0 and min(mean(x),mean(y))<0:
            stop.append('dominated by '+m)
        if m=='FacilityGlobal' and mean(x)<=0 and mean(z)<=0 and sum(a<=0 and b<=0 for a,b in zip(x,z))>=3:
            stop.append('donor term adds no gain on both endpoints')
    check(stop==gate['stop_reasons'] and bool(stop)!=gate['allow_protein'],'stop rule mismatch')
    if stop:check(not list(R.glob('protein*')) and not list(R.glob('adt*')) and not (R/'scale.tsv').exists(),'continued after stop')
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script=sha(Path(__file__)),queues=n,metrics=len(errors),
                max_abs_error=max(errors),participants=len(participants),stop=stop,hashes={p.name:sha(p) for p in R.iterdir() if p.is_file()})
    (P/'result_audit.json').write_text(json.dumps(record,indent=2)+'\n','utf-8')
    print({k:v for k,v in record.items() if k!='hashes'})
if __name__=='__main__':main()
