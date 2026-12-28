"""GR1 read-layer amendment, before ranking. Fix only three separators.
GEO Seurat cell.type vs authors' upstream_labels.Rmd lines 43, 50 and 51.
Keep the original cell.type bytes and the original protocol and analysis locks.
"""
from core import BASE,PRIV,RESULT,digest,lock,require,tables,now,save
from stream import Disk,string,attrs,named
import numpy as np
from collections import Counter
aliases={'gdT-Vd2':'gdT_Vd2','Mono-T-dblt':'Mono_T_dblt','Mac-or-Mono':'Mac_or_Mono'}
def run():
    stamp=lock()
    require(not any(p.exists() for p in [BASE/'cohort_seal.json',PRIV/'queues',RESULT,BASE/'io_receipt.json']),'must precede ranking')
    source=PRIV/'input'/'labels.sealed.txt'
    raw=source.with_name('labels.source.txt')
    original=source.read_bytes()
    rows=original.decode('utf8').splitlines()
    d=tables()
    require(set(rows)-set(d)==set(aliases) and set(d)-set(rows)==set(aliases.values()),'unexpected labels')
    require(all(k.replace('-','_')==v for k,v in aliases.items()),'non-typographic substitution')
    fixed=[aliases.get(x,x) for x in rows]
    require(len(set(fixed))==len(set(rows))==len(d) and set(fixed)==set(d),'not one-to-one')
    back={b:a for a,b in aliases.items()}
    require([back.get(x,x) for x in fixed]==rows,'not reversible')
    with (PRIV/'source.xdr').open('rb',buffering=4194304) as f:obj=Disk(f).selected()
    md=named(obj['meta.data'])
    v,d,a=[string(md[k]) for k in ('visit','alt.subject.id','group')]
    q=v=='Day 0'
    control=np.char.lower(d)=='control'
    require(np.array_equal(control,v==''),'unnamed visit not exclusively control')
    require(np.array_equal(string(md['cell.type'])[q],np.asarray(rows)),'source label rows')
    for key,col in [('donors.txt',d),('ids.txt',string(attrs(obj['meta.data'])['row.names']))]:
        require(np.array_equal(col[q],np.asarray((PRIV/'input'/key).read_text().splitlines())),'D0 alignment')
    arms={str(x):len(set(d[q & (a==x)])) for x in sorted(set(a[q]))}
    require(arms=={'COVR':24,'HC':16} and len(set(d[q]))==40,'donor cardinality')
    with raw.open('xb') as f:f.write(original)
    with source.open('w',encoding='utf8',newline='') as f:f.write('\n'.join(fixed)+'\n')
    receipt=dict(utc=now(),lock=stamp,adapter=digest(__file__),aliases=aliases,
         reason='Reversible spelling-only change. Same 32 labels; no changes to eligibility, exclusions, ranking, weights, or scoring.',
         raw=digest(raw),canonical=digest(source),day0_groups=arms,visits=dict(Counter(v.tolist())),
         technical_control=int(control.sum()),control_iff_missing_visit=True,day0_ids_reconciled=True)
    save(BASE/'io_receipt.json',receipt)
    print(receipt)
if __name__=='__main__':run()
