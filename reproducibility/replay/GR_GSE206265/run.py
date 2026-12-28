"""Orchestrate only after lock. Do not continue across an adverse outcome gate."""
import subprocess,sys,time
from core import BASE,PRIV,RESULT,read,digest,now,save,lock,require,write_rows,hashfiles,verify_archive
import psutil
import cohort,outcomes

def run_child(cmd,env=None):
    print('START',now(),cmd,flush=True)
    with subprocess.Popen(cmd,cwd=BASE,env=env) as p:
        while p.poll() is None:
            if psutil.virtual_memory().available < 9*1024**3:
                p.terminate()
                raise RuntimeError('memory safety stop')
            time.sleep(1)
        require(p.returncode==0,'failed stage '+str(cmd))

def extract():
    require((PRIV/'source.xdr').is_file() and (PRIV/'source.json').is_file(),'download not validated')
    record=read(PRIV/'unpack.json')
    require(record['expanded_bytes']==(PRIV/'source.xdr').stat().st_size,'expanded length mismatch')
    require(record['compressed']==read(PRIV/'source.json')['sha256'],'source mismatch')
    if (PRIV/'input'/'done.txt').exists():return
    run_child([sys.executable,'-B','-u','stream.py'])
def start_ranking(f,n):
    receipt=PRIV/'queues'/f'F{f}_{n}'/'receipt.json'
    if not receipt.exists():
        run_child([sys.executable,'-B','-u','rank.py',str(f),str(n)])
    outcomes.verify_unit(f,n)

def stage(what,**extra):
    line=dict(utc=now(),step=what,**extra)
    print(line,flush=True)
    with (BASE/'run.jsonl').open('a',encoding='utf-8') as log:
        print(__import__('json').dumps(line,ensure_ascii=False),file=log)

def main():
    lock()
    verify_archive()
    if not (BASE/'cohort_seal.json').exists():
        stage('source conversion')
        extract()
        stage('schema, day 0 and donor gate')
        cohort.prepare()
    if '--prepare' in sys.argv:return
    if not (BASE/'queues_sealed.json').exists():
        stage('masked selectors')
        for f in range(1,5):start_ranking(f,8000)
        outcomes.seal()
    if '--rank-only' in sys.argv:return
    require(hashfiles(list((PRIV/'input').iterdir()))==read(BASE/'cohort_seal.json')['input_hashes'],'source input changed')
    p=RESULT/'primary_gate.json'
    if not p.exists():
        stage('release and primary / fair budgets')
        outcomes.compare()
    if not read(p)['allow_protein']:
        stage('STOP after paired comparisons',reasons=read(p)['stop_reasons'])
        return
    p=RESULT/'protein_gate.json'
    if not p.exists():
        stage('protein assessment')
        outcomes.compare(adt=True)
    if not read(p)['allow_scale']:
        stage('STOP after ADT')
        return
    cap=read(BASE/'cohort_seal.json')['folds'][0]['n_query_full']
    sizes=sorted({8000,25000,50000,100000,cap})
    stage('scale',max_query=cap,unavailable=[n for n in sizes if n>cap])
    rows=[]
    for n in sizes:
        if n>cap:continue
        if n>8000:
            if not (PRIV/f'scale_F1_{n}.json').exists():
                run_child([sys.executable,'-B','-c',f'import cohort;cohort.make_scale({n})'])
            start_ranking(1,n)
        met,_=outcomes.evaluate(1,n)
        rc=read(PRIV/'queues'/f'F1_{n}'/'receipt.json')
        rows.append({**rc['timings'],**met['scRIVE']})
        write_rows(RESULT/'scale.tsv',rows)
    stage('complete')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        stage('technical or applicability stop',message=str(exc))
        raise
