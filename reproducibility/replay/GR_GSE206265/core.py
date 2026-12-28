"""Bindings to frozen scRIVE and original study helpers, no refitting of weights."""
from pathlib import Path
import os, sys, json, datetime as dt, hashlib, ast, csv
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy import sparse
BASE=Path(__file__).resolve().parent
PRIV=BASE/'private'
RESULT=BASE/'results'
ARCH=BASE.parent/'Publication/paper/submission/scrive_open_world_q1_v1'
P43=ARCH/'p43_fresh_external_validation_oral_v1'
P39=ARCH/'p39_fresh_external_confirmation_v1'
P50=ARCH/'p50_postaudit_inference_ablation_v1/scripts/run_realdata_ablation_v1.py'
sys.path.insert(0,str(P43/'scripts'))
import run_c19_label_free_selector_v1 as official
sys.path.insert(0,str(P39/'scripts'))
import audit_source_schemas_v1 as schema
from pipeline.scrive_execution_v1 import balanced_capacity_apportionment,select_cells_by_hash
from scrive_p41 import build_donor_robust_facility_order
from scrive_open.ontology import CellOntology
from typing import Sequence
# Use the frozen function without importing the other manuscript-specific analyses.
def extract_order():
    tree=ast.parse(P50.read_text('utf-8'))
    fn,=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='round_robin_order']
    scope={'np':np,'Sequence':Sequence}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(P50),'exec'),scope)
    return scope['round_robin_order']
rotation=extract_order()
CANDIDATE='GSE206265'
def jread(p):
    return Path(p).read_text('utf-8-sig')
def read(p):
    return json.loads(jread(p))
def save(p,data):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n','utf-8')
    t.replace(p)
def write_rows(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def digest(p):
    with Path(p).open('rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()
def require(b,why):
    if not b:raise RuntimeError(why)
def tables():
    with (BASE/'crosswalk.tsv').open(encoding='utf-8') as f:
        d={r['cell.type']:r for r in csv.DictReader(f,delimiter='\t')}
    return d
def hashfiles(paths):
    return {p.relative_to(BASE.parent).as_posix():digest(p) for p in sorted(set(paths))}
def binding():
    paths=[BASE/name for name in ['protocol.md','crosswalk.tsv','source_audit.json','audit_source.py',
        'fetch.py','unpack.py','core.py','cohort.py','rank.py','outcomes.py','run.py',
        'extract.R','stream.py','test_readers.py','test_contract.py']]
    paths.extend((PRIV/'reader'/'rdata').rglob('*.py'))
    paths.extend(BASE/'records'/k for k in read(BASE/'source_audit.json')['provenance'])
    paths.extend((P43/'config').glob('*.json'))
    paths.extend([official.ONTOLOGY_PATH, P50,Path(official.__file__),Path(official.base.__file__),Path(schema.__file__)])
    for folder in [P39/'pipeline',P39/'src',official.P41_ROOT/'src',official.P42_ROOT/'src']:
        paths.extend(folder.rglob('*.py'))
    paths.extend((P39/'config').glob('*.json'))
    paths.extend([official.EXECUTION_LOCK,official.P42_ROOT/'locks'/'scrive_method_lock_v1.json'])
    return hashfiles(paths)

def verify_archive():
    master=read(official.EXECUTION_LOCK)
    old=official.P42_ROOT/'locks'/'scrive_method_lock_v1.json'
    require(digest(old)==master['P42_method_lock_sha256'],'original weight lock mismatch')
    checked=0
    for folder,record in [(P43,master),(ARCH,read(old))]:
        for name,value in record['locked_file_hashes'].items():
            if name.endswith('.py') or name.startswith('config/'):
                require(digest(folder/name)==value,'source differs: '+name)
                checked+=1
    return checked
def lock(verify=True):
    p=BASE/'GR1.lock.json'
    entry=read(p)
    if verify:require(binding()==entry['files'],'pinned files differ; no further computation')
    return digest(p)
def ontology():
    ob=CellOntology.from_obographs_json(official.ONTOLOGY_PATH)
    require(all(not v['node'] or v['node'] in ob.nodes for v in tables().values()),'invalid ontology term')
    return ob
CFG=read(P43/'config/dataset_evaluation_registry_v1.json')['cohort']
EVAL=read(P43/'config/outcome_evaluation_registry_v1.json')
BUDGET=np.array([0.,*EVAL['action_budgets']])
EXCLUDE={v['cell.type'] for v in tables().values() if v['scope']=='exclude'}
EXCLUDE.update(EVAL['technical_label_policy']['excluded_exact_values'])
EXCLUDE.update(['NA','Unassigned','Unknown','Doublet','Unclassified'])
if __name__=='__main__':
    import importlib.metadata as md
    ob=ontology()
    print([(k,ob.labels.get(row['node'])) for k,row in tables().items() if row['node']])
    require(digest(official.ONTOLOGY_PATH)==read(official.EXECUTION_CONFIG)['inherited_component_hashes']['ontology_obographs_sha256'],'ontology hash')
    if '--seal' in sys.argv:
        p=BASE/'GR1.lock.json'
        require(not p.exists(),'lock already exists')
        require(not RESULT.exists() and not (PRIV/'queues').exists(),'cannot lock after ranking')
        audit=read(BASE/'source_audit.json')
        require(not (audit['content_matches'] or audit['filename_matches']),'history requires inspection')
        require(all(digest(BASE/'records'/k)==v['sha256'] for k,v in audit['provenance'].items()),'origin records changed')
        save(p,dict(created_utc=now(),version='GR1',files=binding(),inherited_checks=verify_archive(),env={k:md.version(k) for k in ('numpy','scipy','pandas','psutil','scikit-learn')},python=sys.version))
        print('SEALED',lock())
